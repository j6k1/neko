#![allow(incomplete_features)]
#![feature(generic_const_exprs)]
#![feature(portable_simd)]

extern crate rand;
extern crate rand_distr;
extern crate rand_xorshift;
extern crate statrs;
extern crate parking_lot;
extern crate rayon;
extern crate libc;

extern crate usiagent;
extern crate nncombinator;
extern crate core;

use usiagent::output::USIStdErrorWriter;
use usiagent::UsiAgent;
use crate::error::ApplicationError;
use crate::nn::EvalutorCreator;
use crate::player::Neko;

pub mod evalutor;
pub mod transposition_table;
pub mod error;
pub mod search;
pub mod player;
pub mod layer;
pub mod nn;
pub mod device;
pub mod features;
fn main() {
    match run() {
        Ok(()) => (),
        Err(ref e) =>  {
            let _ = USIStdErrorWriter::write(&e.to_string());
        }
    };
}
fn run() -> Result<(),ApplicationError> {
    let agent = UsiAgent::new(Neko::new(move | model_name | EvalutorCreator::create(String::from("data"),model_name.clone())));

    let r = agent.start_default(|on_error_handler, e| {
        match on_error_handler {
            Some(ref h) => {
                let _ = h.lock().map(|h| h.call(e));
            },
            None => (),
        }
    });
    r.map_err(|_| ApplicationError::AgentRunningError(String::from(
        "An error occurred while running USIAgent. See log for details..."
    )))
}