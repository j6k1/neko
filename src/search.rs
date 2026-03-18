use std::collections::VecDeque;
use std::marker::PhantomData;
use std::ops::{Add, Deref, Neg, Sub};
use std::sync::{Arc, atomic, mpsc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};
use nncombinator::arr::Arr;
use nncombinator::layer::{ForwardAll, PreTrain};
use rand::Rng;
use rand::rngs::ThreadRng;
use rayon::ThreadPool;
use usiagent::command::{UsiInfoSubCommand, UsiScore, UsiScoreMate};
use usiagent::error::EventHandlerError;
use usiagent::event::{EventDispatcher, MapEventKind, UserEvent, UserEventDispatcher, UserEventKind, UserEventQueue, USIEventDispatcher};
use usiagent::hash::KyokumenHash;
use usiagent::logger::Logger;
use usiagent::math::Prng;
use usiagent::move_orderer::{MoveOrderer, UnusedQuietSee};
use usiagent::movepick::{MovePicker, RandomPicker};
use usiagent::OnErrorHandler;
use usiagent::player::InfoSender;
use usiagent::rule::{CaptureOrPawnPromotions, Evasions, LegalMove, QuietsWithoutPawnPromotions, Rule, SquareToPoint, State};
use usiagent::shogi::{KomaKind, MochigomaCollections, MochigomaKind, ObtainKind, Teban};
use crate::error::ApplicationError;
use crate::evalutor::Evalutor;
use crate::features::HalfKP;
use crate::transposition_table::{TT, TTPartialEntry, ZobristHash, Score, Bound};
use crate::nn::FEATURES_NUM;

pub const TURN_LIMIT:u32 = 10000;
pub const BASE_DEPTH:u32 = 14;
pub const MAX_DEPTH:u32 = 14;
pub const MAX_THREADS:u32 = 8;
pub const FACTOR_FOR_NUMBER_OF_NODES_PER_THREAD:u8 = 14;
pub const NODES_PER_LEAF_NODE:u16 = 5;

pub struct Environment<L,S> where L: Logger, S: InfoSender {
    pub event_queue:Arc<Mutex<UserEventQueue>>,
    pub info_sender:S,
    pub on_error_handler:Arc<Mutex<OnErrorHandler<L>>>,
    pub hasher:Arc<KyokumenHash<u64>>,
    pub limit:Option<Instant>,
    pub turn_limit:Option<Instant>,
    pub base_depth:u32,
    pub max_depth:u32,
    pub max_threads:u32,
    pub factor_nodes_per_thread:u8,
    pub nodes_per_leaf_node:u16,
    pub abort:Arc<AtomicBool>,
    pub stop:Arc<AtomicBool>,
    pub quited:Arc<AtomicBool>,
    pub transposition_table:Arc<TT<u64,Score,{1<<20},4>>,
    pub move_orderer:MoveOrderer<UnusedQuietSee>,
    pub nodes:Arc<AtomicU64>
}
impl<L,S> Clone for Environment<L,S> where L: Logger, S: InfoSender {
    fn clone(&self) -> Self {
        Environment {
            event_queue:Arc::clone(&self.event_queue),
            info_sender:self.info_sender.clone(),
            on_error_handler:Arc::clone(&self.on_error_handler),
            hasher:Arc::clone(&self.hasher),
            limit:self.limit.clone(),
            turn_limit:self.turn_limit.clone(),
            base_depth:self.base_depth,
            max_depth:self.max_depth,
            max_threads:self.max_threads,
            factor_nodes_per_thread:self.factor_nodes_per_thread,
            nodes_per_leaf_node:self.nodes_per_leaf_node,
            abort:Arc::clone(&self.abort),
            stop:Arc::clone(&self.stop),
            quited:Arc::clone(&self.quited),
            transposition_table:self.transposition_table.clone(),
            move_orderer:self.move_orderer.clone(),
            nodes:Arc::clone(&self.nodes),
        }
    }
}
#[derive(Debug)]
pub enum EvaluationResult {
    Immediate(Score, VecDeque<LegalMove>, ZobristHash<u64>),
    Timeout
}
#[derive(Debug)]
pub enum RootEvaluationResult {
    Immediate(Score, VecDeque<LegalMove>, ZobristHash<u64>, u32),
    Timeout
}
impl<L,S> Environment<L,S> where L: Logger, S: InfoSender {
    pub fn new(event_queue:Arc<Mutex<UserEventQueue>>,
               info_sender:S,
               on_error_handler:Arc<Mutex<OnErrorHandler<L>>>,
               hasher:Arc<KyokumenHash<u64>>,
               limit:Option<Instant>,
               turn_limit:Option<Instant>,
               base_depth:u32,
               max_depth:u32,
               max_threads:u32,
               factor_nodes_per_thread:u8,
               nodes_per_leaf_node:u16,
               transposition_table: &Arc<TT<u64,Score,{1 << 20},4>>
    ) -> Environment<L,S> {
        let abort = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let quited = Arc::new(AtomicBool::new(false));

        Environment {
            event_queue:event_queue,
            info_sender:info_sender,
            on_error_handler:on_error_handler,
            hasher:hasher,
            limit:limit,
            turn_limit:turn_limit,
            base_depth:base_depth,
            max_depth:max_depth,
            max_threads:max_threads,
            factor_nodes_per_thread:factor_nodes_per_thread,
            nodes_per_leaf_node:nodes_per_leaf_node,
            abort:abort,
            stop:stop,
            quited:quited,
            transposition_table:Arc::clone(transposition_table),
            move_orderer:MoveOrderer::new(base_depth as usize),
            nodes:Arc::new(AtomicU64::new(0))
        }
    }
}
pub struct GameState<'a> {
    pub teban:Teban,
    pub state:&'a Arc<State>,
    pub rng:&'a mut ThreadRng,
    pub alpha:Score,
    pub beta:Score,
    pub best_score:Score,
    pub m:Option<LegalMove>,
    pub prev_kind:KomaKind,
    pub move_history:&'a mut Vec<Option<(u8,u8)>>,
    pub pv:&'a VecDeque<LegalMove>,
    pub mc:&'a Arc<MochigomaCollections>,
    pub zh:ZobristHash<u64>,
    pub depth:u32,
    pub current_depth:u32,
    pub base_depth:u32,
    pub max_depth:u32
}
pub struct Root<L,S,M>
    where L: Logger + Send + 'static,
          S: InfoSender,
          M: ForwardAll<Input=HalfKP<FEATURES_NUM>, Output=Arr<f32, 1>> +
             PreTrain<f32> + Send + Sync + 'static,
          <M as PreTrain<f32>>::OutStack: Send + Sync + 'static {
    l:PhantomData<L>,
    s:PhantomData<S>,
    m:PhantomData<M>
}
const TIMELIMIT_MARGIN:u64 = 50;

pub trait Search<L,S,M>: Sized
    where L: Logger + Send + 'static,
          S: InfoSender,
          M: ForwardAll<Input=HalfKP<FEATURES_NUM>, Output=Arr<f32, 1>> +
             PreTrain<f32> + Send + Sync + 'static,
          <M as PreTrain<f32>>::OutStack: Send + Sync + 'static {
    fn search<'a,'b>(&self,env:&mut Environment<L,S>, gs:&mut GameState<'a>,
                     event_dispatcher:&mut UserEventDispatcher<'b,Self,ApplicationError,L>,
                     evalutor: &Arc<Evalutor<M>>) -> Result<EvaluationResult,ApplicationError>;
    fn timelimit_reached(&self,env:&mut Environment<L,S>) -> bool {
        env.turn_limit.map(|l| l - Instant::now() <= Duration::from_millis(TIMELIMIT_MARGIN)).unwrap_or(false)
    }

    fn send_info(&self, env:&mut Environment<L,S>,
                 depth:u32, seldepth:u32, pv:&VecDeque<LegalMove>, score:&Score) -> Result<(),ApplicationError>
        where Arc<Mutex<OnErrorHandler<L>>>: Send + 'static {

        let mut commands: Vec<UsiInfoSubCommand> = Vec::new();

        match score {
            Score::INFINITE => {
                commands.push(UsiInfoSubCommand::Score(UsiScore::Mate(UsiScoreMate::Plus)))
            },
            Score::NEGINFINITE => {
                commands.push(UsiInfoSubCommand::Score(UsiScore::Mate(UsiScoreMate::Minus)))
            },
            Score::Value(s) => {
                commands.push(UsiInfoSubCommand::Score(UsiScore::Cp(*s as i64)))
            }
        }

        commands.push(UsiInfoSubCommand::Depth(depth));

        if depth < seldepth {
            commands.push(UsiInfoSubCommand::SelDepth(seldepth));
        }

        if pv.len() > 0 {
            commands.push(UsiInfoSubCommand::CurrMove(pv[0].to_move()));
            commands.push(UsiInfoSubCommand::Pv(pv.clone().into_iter().map(|m| m.to_move()).collect()));
        }

        Ok(env.info_sender.send(commands)?)
    }
}
impl<L,S,M> Root<L,S,M>
    where L: Logger + Send + 'static,
          S: InfoSender,
          M: ForwardAll<Input=HalfKP<FEATURES_NUM>, Output=Arr<f32, 1>> +
             PreTrain<f32> + Send + Sync + 'static,
          <M as PreTrain<f32>>::OutStack: Send + Sync + 'static {
    pub fn new() -> Root<L,S,M> {
        Root {
            l:PhantomData::<L>,
            s:PhantomData::<S>,
            m:PhantomData::<M>
        }
    }

    pub fn create_event_dispatcher<'a,T>(on_error_handler:&Arc<Mutex<OnErrorHandler<L>>>,stop:&Arc<AtomicBool>,quited:&Arc<AtomicBool>)
                                         -> UserEventDispatcher<'a,T,ApplicationError,L> {

        let mut event_dispatcher = USIEventDispatcher::new(&on_error_handler);

        {
            let stop = stop.clone();

            event_dispatcher.add_handler(UserEventKind::Stop, move |_,e| {
                match e {
                    &UserEvent::Stop => {
                        stop.store(true,atomic::Ordering::Release);
                        Ok(())
                    },
                    e => Err(EventHandlerError::InvalidState(e.event_kind())),
                }
            });
        }

        {
            let stop = stop.clone();
            let quited = quited.clone();

            event_dispatcher.add_handler(UserEventKind::Quit, move |_,e| {
                match e {
                    &UserEvent::Quit => {
                        quited.store(true,atomic::Ordering::Release);
                        stop.store(true,atomic::Ordering::Release);
                        Ok(())
                    },
                    e => Err(EventHandlerError::InvalidState(e.event_kind())),
                }
            });
        }

        event_dispatcher
    }
}
impl<L,S,M> Search<L,S,M> for Root<L,S,M>
    where L: Logger + Send + 'static,
          S: InfoSender,
          M: ForwardAll<Input=HalfKP<FEATURES_NUM>, Output=Arr<f32, 1>> +
             PreTrain<f32> + Send + Sync + 'static,
          <M as PreTrain<f32>>::OutStack: Send + Sync + 'static {
    fn search<'a,'b>(&self,env:&mut Environment<L,S>, gs:&mut GameState<'a>,
                     _:&mut UserEventDispatcher<'b,Root<L,S,M>,ApplicationError,L>,
                     evalutor: &Arc<Evalutor<M>>) -> Result<EvaluationResult,ApplicationError> {
        let search = Recursive::new();

        let mut event_dispatcher = Self::create_event_dispatcher::<Recursive<L,S,M>>(
            &env.on_error_handler, &env.stop, &env.quited
        );

        let mut r = EvaluationResult::Immediate(Score::NEGINFINITE,VecDeque::new(),gs.zh.clone());

        let mut pv = VecDeque::new();
        let mut best_score = Score::NEGINFINITE;

        for depth in 1..=gs.base_depth {
           let mut gs = GameState {
                teban: gs.teban,
                state: gs.state,
                rng: gs.rng,
                alpha: gs.alpha,
                beta: gs.beta,
                best_score: best_score,
                m: None,
                prev_kind: KomaKind::Blank,
                move_history: gs.move_history,
                pv: &pv,
                mc: gs.mc,
                zh: gs.zh.clone(),
                depth: depth,
                current_depth: gs.current_depth,
                base_depth: gs.base_depth,
                max_depth: gs.max_depth
            };

            r = search.search(env,&mut gs,&mut event_dispatcher, evalutor)?;

            match r {
                EvaluationResult::Immediate(s,ref mvs,_) => {
                    pv = mvs.clone();
                    best_score = -s;
                },
                _ => {}
            }
        }

        Ok(r)
    }
}
pub struct Recursive<L,S,M>
    where L: Logger + Send + 'static,
          S: InfoSender,
          M: ForwardAll<Input=HalfKP<FEATURES_NUM>, Output=Arr<f32, 1>> +
             PreTrain<f32> + Send + Sync + 'static,
          <M as PreTrain<f32>>::OutStack: Send + Sync + 'static {
    l:PhantomData<L>,
    s:PhantomData<S>,
    m:PhantomData<M>,
}
impl<L,S,M> Recursive<L,S,M>
    where L: Logger + Send + 'static,
          S: InfoSender,
          M: ForwardAll<Input=HalfKP<FEATURES_NUM>, Output=Arr<f32, 1>> +
             PreTrain<f32> + Send + Sync + 'static,
          <M as PreTrain<f32>>::OutStack: Send + Sync + 'static {
    pub fn new() -> Recursive<L,S,M> {
        Recursive {
            l:PhantomData::<L>,
            s:PhantomData::<S>,
            m:PhantomData::<M>
        }
    }

    pub fn is_obtained_ou(&self,m:LegalMove) -> Result<bool,ApplicationError> {
        Ok(Some(ObtainKind::Ou) == m.obtained())
    }

    pub fn search_child_node<'a, 'b>(&self, env: &mut Environment<L, S>, gs: &mut GameState<'a>,
                                     m:LegalMove,pv:&VecDeque<LegalMove>,
                                     alpha:Score,
                                     event_dispatcher: &mut UserEventDispatcher<'b, Recursive<L,S,M>, ApplicationError, L>,
                                     evalutor: &Arc<Evalutor<M>>) -> Result<EvaluationResult, ApplicationError> {
        let o = match m {
            LegalMove::To(m) => m.obtained().and_then(|o| MochigomaKind::try_from(o).ok()),
            _ => None
        };

        let depth = gs.depth;

        let piece_index = env.move_orderer.calc_piece_index(gs.teban,gs.state,m)?;

        let zh = gs.zh.updated(&env.hasher, gs.teban, gs.state.get_banmen(), gs.mc, m.to_applied_move(), &o);

        let next = Rule::apply_move_none_check(&gs.state, gs.teban, gs.mc, m.to_applied_move());

        match next {
            (state, mc, _) => {
                let prev_kind = match m {
                    LegalMove::To(mv) => {
                        let (x,y) = mv.src().square_to_point();

                        gs.state.get_banmen().0[y as usize][x as usize]
                    },
                    _ => KomaKind::Blank
                };

                let state = Arc::new(state);

                let mc = Arc::new(mc);

                gs.move_history.push(Some((piece_index as u8,m.dst() as u8)));

                let mut gs = GameState {
                    teban: gs.teban.opposite(),
                    state: &state,
                    rng: gs.rng,
                    alpha: -gs.beta,
                    beta: -alpha,
                    best_score: gs.best_score,
                    m: Some(m),
                    prev_kind: prev_kind,
                    move_history: gs.move_history,
                    pv: pv,
                    mc: &mc,
                    zh: zh.clone(),
                    depth: depth - 1,
                    current_depth: gs.current_depth + 1,
                    base_depth: gs.base_depth,
                    max_depth: gs.max_depth
                };

                let strategy = Recursive::new();

                let r = strategy.search(env, &mut gs, event_dispatcher, evalutor);

                gs.move_history.pop();

                r
            }
        }
    }
}
impl<L,S,M> Search<L,S,M> for Recursive<L,S,M>
    where L: Logger + Send + 'static,
          S: InfoSender,
          M: ForwardAll<Input=HalfKP<FEATURES_NUM>, Output=Arr<f32, 1>> +
             PreTrain<f32> + Send + Sync + 'static,
          <M as PreTrain<f32>>::OutStack: Send + Sync + 'static {
    fn search<'a,'b>(&self, env: &mut Environment<L, S>, gs: &mut GameState<'a>,
                      event_dispatcher: &mut UserEventDispatcher<'b, Recursive<L,S,M>, ApplicationError, L>,
                      evalutor: &Arc<Evalutor<M>>) -> Result<EvaluationResult, ApplicationError> {
        env.nodes.fetch_add(1,Ordering::Release);

        if env.abort.load(Ordering::Acquire) ||
            env.stop.load(Ordering::Acquire) ||
            self.timelimit_reached(env) {
            return Ok(EvaluationResult::Timeout);
        }

        let prev_move = gs.m.clone();

        if Rule::in_check(gs.teban.opposite(),&gs.state) {
            if let Some(m) = prev_move.clone() {
                let mut mvs = VecDeque::new();

                mvs.push_front(m);

                return Ok(EvaluationResult::Immediate(Score::INFINITE, mvs, gs.zh.clone()));
            }
        }

        if let Some(prev_move) = gs.m.clone() {
            let r = env.transposition_table.get(&gs.zh).map(|tte| tte.deref().clone());

            if let Some(TTPartialEntry {
                            depth: d,
                            score: s,
                            beta: _,
                            alpha: _,
                            bound,
                            best_move: _
                        }) = r {

                if (bound == Bound::Exact && d as u32 >= gs.depth) ||
                    (bound == Bound::LowerBound && d as u32 >= gs.depth && s >= gs.beta) ||
                    (bound == Bound::UpperBound && d as u32 >= gs.depth && s <= gs.alpha) {
                    let mut mvs = VecDeque::new();

                    mvs.push_front(prev_move);

                    return Ok(EvaluationResult::Immediate(s,mvs,gs.zh.clone()));
                }
            }
        }

        if gs.depth == 0 {
            let s = Score::Value(evalutor.evalute(gs.teban,gs.state,gs.mc)?);

            let mut mvs = VecDeque::new();

            prev_move.map(|m| mvs.push_front(m));

            return Ok(EvaluationResult::Immediate(s,mvs,gs.zh.clone()))
        }

        let start_alpha = gs.alpha;
        let mut quiet_alpha = gs.alpha;
        let mut alpha = gs.alpha;
        let beta = gs.beta;
        let mut scoreval = Score::NEGINFINITE;
        let mut best_moves = VecDeque::new();

        let mut picker = RandomPicker::new(Prng::new(gs.rng.gen()));

        let count = if Rule::in_check(gs.teban,&gs.state) {
            1
        } else {
            2
        };

        let tt_move = if let Some(TTPartialEntry {
                                      depth: d,
                                      score: _,
                                      beta: _,
                                      alpha: _,
                                      bound: _,
                                      best_move: m
                                  }) = env.transposition_table.get(&gs.zh).map(|tte| tte.deref().clone()) {
            m
        } else {
            None
        };

        let pv_move = if gs.pv.len() > gs.current_depth as usize {
            Some(gs.pv[gs.current_depth as usize])
        } else {
            None
        };

        let pv_non = VecDeque::new();

        let mut quiet_moves = Vec::with_capacity(593);

        for i in 0..count {
            if i == 0 && Rule::in_check(gs.teban,&gs.state) {
                Rule::generate_moves::<Evasions>(gs.teban, &gs.state, &gs.mc, &mut picker)?;
            } else if i == 0 {
                Rule::generate_moves::<CaptureOrPawnPromotions>(gs.teban, &gs.state, &gs.mc, &mut picker)?;
            } else {
                Rule::generate_moves::<QuietsWithoutPawnPromotions>(gs.teban, &gs.state, &gs.mc, &mut picker)?;
            }

            for (m,_) in env.move_orderer.ordering(
                &mut picker, gs.current_depth, gs.teban, &gs.state, gs.m, tt_move,pv_move,gs.prev_kind,gs.move_history)? {
                if m.obtained().is_none() {
                    quiet_moves.push(m);
                }

                if self.is_obtained_ou(m)? {
                    env.transposition_table.update(&gs.zh,gs.depth as i8,scoreval,beta,alpha,Bound::Exact,Some(m));

                    let mut mvs = VecDeque::new();

                    mvs.push_front(m);
                    prev_move.map(|m| mvs.push_front(m));

                    return Ok(EvaluationResult::Immediate(Score::INFINITE,mvs,gs.zh.clone()));
                }

                let pv = if pv_move.map(|pm| pm == m).unwrap_or(false) {
                    gs.pv
                } else {
                    &pv_non
                };

                match self.search_child_node(env,gs,m,pv,alpha,event_dispatcher,evalutor)? {
                    EvaluationResult::Immediate(s, mvs, zh) => {
                        let s = -s;

                        if s > scoreval {
                            scoreval = s;

                            best_moves = mvs;

                            if gs.current_depth == 0 && s > gs.best_score {
                                self.send_info(env, gs.base_depth, gs.current_depth, &best_moves, &scoreval)?;
                            }

                            if scoreval >= beta {
                                if Score::INFINITE == scoreval {
                                    env.transposition_table.update(&gs.zh,gs.depth as i8,scoreval,beta,alpha,Bound::Exact,Some(m));
                                } else {
                                    env.transposition_table.update(&gs.zh,gs.depth as i8,scoreval,beta,alpha,Bound::LowerBound,Some(m));
                                }

                                match m {
                                    LegalMove::To(mv) if mv.obtained().is_none() => {
                                        if !mv.is_nari() {
                                            env.move_orderer.update_killer(gs.current_depth, m)?;

                                            let _ = prev_move.map(|prev_move| {
                                                env.move_orderer.update_counter_move(m, gs.teban, prev_move, gs.prev_kind)
                                            }).unwrap_or(Ok(()))?;
                                        }

                                        env.move_orderer.update_improve_history(gs.teban,&gs.state,m,gs.depth,gs.move_history)?;
                                    },
                                    LegalMove::Put(_) => {
                                        env.move_orderer.update_killer(gs.current_depth, m)?;

                                        let _ = prev_move.map(|prev_move| {
                                            env.move_orderer.update_counter_move(m,gs.teban,prev_move,gs.prev_kind)
                                        }).unwrap_or(Ok(()))?;

                                        env.move_orderer.update_improve_history(gs.teban,&gs.state,m,gs.depth,gs.move_history)?;
                                    },
                                    _ => ()
                                };

                                prev_move.map(|m| best_moves.push_front(m));
                                return Ok(EvaluationResult::Immediate(scoreval, best_moves, gs.zh.clone()));
                            }
                        }

                        if m.obtained().is_none() && quiet_alpha < s {
                            quiet_alpha = s;
                        }

                        if alpha < s {
                            alpha = s;
                        }
                    },
                    EvaluationResult::Timeout if gs.current_depth == 0 => {
                        prev_move.map(|m| best_moves.push_front(m));
                        return Ok(EvaluationResult::Immediate(scoreval, best_moves, gs.zh.clone()));
                    },
                    EvaluationResult::Timeout => {
                        return Ok(EvaluationResult::Timeout);
                    }
                }
            }
        }

        if quiet_alpha == start_alpha {
            for m in quiet_moves {
                env.move_orderer.update_degrade_history(gs.teban,&gs.state,m,gs.depth)?;
            }
        }

        if scoreval <= start_alpha {
            env.transposition_table.update(&gs.zh, gs.depth as i8, scoreval, beta, alpha, Bound::UpperBound, None);
        }

        prev_move.map(|m| best_moves.push_front(m));

        Ok(EvaluationResult::Immediate(scoreval, best_moves, gs.zh.clone()))
    }
}