use std::{error, fmt};
use std::sync::mpsc::RecvError;
use nncombinator::error::{DeviceError, EvaluateError, LayerInstantiationError, ModelLoadError, TrainingError};
use rayon::ThreadPoolBuildError;
use usiagent::error::{EventDispatchError, InfoSendError, InvalidInputError, LimitSizeError, PlayerError, UsiProtocolError};
use usiagent::event::{EventQueue, UserEvent, UserEventKind};

#[derive(Debug)]
pub enum ApplicationError {
    AgentRunningError(String),
    LogicError(String),
    InvalidStateError(String),
    EventDispatchError(String),
    InfoSendError(InfoSendError),
    RecvError(RecvError),
    ThreadPoolBuildError(ThreadPoolBuildError),
    UsiProtocolError(UsiProtocolError),
    LimitSizeError(LimitSizeError),
    ModelLoadError(ModelLoadError),
    EvaluateError(EvaluateError),
    TrainingError(TrainingError),
    DeviceError(DeviceError),
    LayerInstantiationError(LayerInstantiationError),
    InvalidInputError(InvalidInputError)
}
impl fmt::Display for ApplicationError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            ApplicationError::AgentRunningError(ref s) => write!(f, "{}",s),
            ApplicationError::LogicError(ref s) => write!(f,"{}",s),
            ApplicationError::InvalidStateError(ref s) => write!(f,"{}",s),
            ApplicationError::EventDispatchError(ref s) => write!(f,"{}",s),
            ApplicationError::InfoSendError(ref e) => write!(f,"{}",e),
            ApplicationError::RecvError(ref e) => write!(f, "{}",e),
            ApplicationError::ThreadPoolBuildError(ref e) => write!(f,"{}",e),
            ApplicationError::UsiProtocolError(ref e) => write!(f,"{}",e),
            ApplicationError::LimitSizeError(ref e) => write!(f,"{}",e),
            ApplicationError::ModelLoadError(ref e) => write!(f,"{}",e),
            ApplicationError::EvaluateError(ref e) => write!(f,"{}",e),
            ApplicationError::TrainingError(ref e) => write!(f,"{}",e),
            ApplicationError::DeviceError(ref e) => write!(f,"{}",e),
            ApplicationError::LayerInstantiationError(ref e) => write!(f,"{}",e),
            ApplicationError::InvalidInputError(ref e) => write!(f,"{}",e),
        }
    }
}
impl error::Error for ApplicationError {
    fn description(&self) -> &str {
        match *self {
            ApplicationError::AgentRunningError(_) => "An error occurred while running USIAgent.",
            ApplicationError::LogicError(_) => "Logic error.",
            ApplicationError::InvalidStateError(_) => "Invalid state.",
            ApplicationError::EventDispatchError(_) => "An error occurred while processing the event.",
            ApplicationError::InfoSendError(_) => "An error occurred when sending info command.",
            ApplicationError::RecvError(_) => "An error occurred while receiving the message.",
            ApplicationError::ThreadPoolBuildError(_) => "Failed to create thread pool.",
            ApplicationError::UsiProtocolError(_) => "An error occurred in the parsing or string generation process of string processing according to the USI protocol.",
            ApplicationError::LimitSizeError(_) => "Size exceeds the upper limit.",
            ApplicationError::ModelLoadError(_) => "An error occurred while loading the neural network model.",
            ApplicationError::EvaluateError(_) => "An error occurred when running the neural network.",
            ApplicationError::TrainingError(_) => "An error occurred while training the model.",
            ApplicationError::DeviceError(_) => "An error occurred during device initialization.",
            ApplicationError::LayerInstantiationError(_) => "An unexpected error occurred during layer instantiation.",
            ApplicationError::InvalidInputError(_) => "Invalid input.",
        }
    }

    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match *self {
            ApplicationError::AgentRunningError(_) => None,
            ApplicationError::LogicError(_) => None,
            ApplicationError::InvalidStateError(_) => None,
            ApplicationError::EventDispatchError(_) => None,
            ApplicationError::InfoSendError(ref e) => Some(e),
            ApplicationError::RecvError(ref e) => Some(e),
            ApplicationError::ThreadPoolBuildError(ref e) => Some(e),
            ApplicationError::UsiProtocolError(ref e) => Some(e),
            ApplicationError::LimitSizeError(ref e) => Some(e),
            ApplicationError::ModelLoadError(ref e) => Some(e),
            ApplicationError::EvaluateError(ref e) => Some(e),
            ApplicationError::TrainingError(ref e) => Some(e),
            ApplicationError::DeviceError(ref e) => Some(e),
            ApplicationError::LayerInstantiationError(ref e) => Some(e),
            ApplicationError::InvalidInputError(ref e) => Some(e),
        }
    }
}
impl PlayerError for ApplicationError {}
impl From<UsiProtocolError> for ApplicationError {
    fn from(err: UsiProtocolError) -> ApplicationError {
        ApplicationError::UsiProtocolError(err)
    }
}
impl<'a> From<EventDispatchError<'_, EventQueue<UserEvent, UserEventKind>, UserEvent, ApplicationError>> for ApplicationError {
    fn from(err: EventDispatchError<'_, EventQueue<UserEvent, UserEventKind>, UserEvent, ApplicationError>) -> Self {
        ApplicationError::EventDispatchError(format!("{}",err))
    }
}
impl From<RecvError> for ApplicationError {
    fn from(err: RecvError) -> ApplicationError {
        ApplicationError::RecvError(err)
    }
}
impl From<ThreadPoolBuildError> for ApplicationError {
    fn from(err: ThreadPoolBuildError) -> ApplicationError {
        ApplicationError::ThreadPoolBuildError(err)
    }
}
impl From<InfoSendError> for ApplicationError {
    fn from(err: InfoSendError) -> ApplicationError {
        ApplicationError::InfoSendError(err)
    }
}
impl From<LimitSizeError> for ApplicationError {
    fn from(err: LimitSizeError) -> ApplicationError {
        ApplicationError::LimitSizeError(err)
    }
}
impl From<ModelLoadError> for ApplicationError {
    fn from(err: ModelLoadError) -> ApplicationError {
        ApplicationError::ModelLoadError(err)
    }
}
impl From<EvaluateError> for ApplicationError {
    fn from(err: EvaluateError) -> ApplicationError {
        ApplicationError::EvaluateError(err)
    }
}
impl From<TrainingError> for ApplicationError {
    fn from(err: TrainingError) -> ApplicationError {
        ApplicationError::TrainingError(err)
    }
}
impl From<DeviceError> for ApplicationError {
    fn from(err: DeviceError) -> ApplicationError {
        ApplicationError::DeviceError(err)
    }
}
impl From<LayerInstantiationError> for ApplicationError {
    fn from(err: LayerInstantiationError) -> ApplicationError {
        ApplicationError::LayerInstantiationError(err)
    }
}
impl From<InvalidInputError> for ApplicationError {
    fn from(err: InvalidInputError) -> ApplicationError {
        ApplicationError::InvalidInputError(err)
    }
}
