use std::fmt::Debug;
use std::simd::Simd;
use libc::{size_t};
use rayon::prelude::{ParallelIterator, IntoParallelRefIterator, IndexedParallelIterator};

use nncombinator::arr::{SerializedVec};
use nncombinator::mem::{AsRawSlice};
use nncombinator::arr::{Arr, Arr2};
use nncombinator::device::{DeviceCpu};
use nncombinator::error::{EvaluateError, TrainingError, TypeConvertError};
use nncombinator::layer::{BatchDataType, BatchSize};
use nncombinator::ope::UnitValue;
use crate::features::{HalfKP, HalfKPListView, HalfKPView};
#[cfg(feature = "cuda")]
use nncombinator::cuda::kernel::device::{BackwardLinear, BackwardLinearArgs, BackwardLinearBatch, BackwardLinearBatchArgs, LinearGradientBatch, LinearGradientBatchArgs, ReduceLinearBatch, ReduceLinearBatchArgs};
#[cfg(feature = "cuda")]
use nncombinator::device::{DeviceAllocator, DeviceGpu};
#[cfg(feature = "cuda")]
use nncombinator::cuda::{CudaConstPtr, CudaTensor1dPtr, CudaTensor2dPtr, CudaVec, CudaVecView, Kernel, WriteMemory, MemoryMoveTo, CudaPtr, CudaTensor1dPtrView, AsCudaPtr, AsCudaMutPtr, CudaMutPtr, ReadMemory};
#[cfg(feature = "cuda")]
use nncombinator::cuda::allocator::CudaAllocator;
#[cfg(feature = "cuda")]
use crate::kernel::{Accumulator, AccumulatorArgs, AccumulatorBatch, AccumulatorBatchArgs, TransformFeaturesForward, TransformFeaturesForwardArgs, TransformFeaturesForwardBatch, TransformFeaturesForwardBatchArgs, TransformFeaturesGradient, TransformFeaturesGradientArgs, TransformFeaturesGradientBatch, TransformFeaturesGradientBatchArgs, TransformFeaturesInputToBits, TransformFeaturesInputToBitsArgs};

pub trait DeviceFeatureTransform<U,T,B,const NI: usize,const NO: usize>
    where U: UnitValue<U>, [(); NO*2]: {
    type Output: BatchDataType + Debug + 'static;
    type BatchOutput: BatchSize + Debug + 'static;
    fn forward_feature_transform<'a>(&self,bias:&B,units:&T,input:HalfKPView<'a,NI>) -> Result<Self::Output,EvaluateError>;
    fn backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPView<'a,NI>,loss:&'a Self::Output) -> Result<T,TrainingError>;
    fn backward_feature_transform_bias_gradient<'a>(&self,loss:&'a Self::Output) -> Result<B,TrainingError>;
    fn batch_forward_feature_transform<'a>(&self,bias:&B,units:&T,input:HalfKPListView<'a,NI>) -> Result<Self::BatchOutput,TrainingError>;
    fn batch_backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPListView<'a,NI>,loss:&'a Self::BatchOutput) -> Result<T,TrainingError>;
    fn batch_feature_transform_bias_gradient<'a>(&self,loss:&'a Self::BatchOutput) -> Result<B,TrainingError>;
}
#[cfg(target_feature = "avx512f")]
pub const LANES_F32: usize = 16;

#[cfg(all(target_feature = "avx2", not(target_feature = "avx512f")))]
pub const LANES_F32: usize = 8;

#[cfg(all(target_arch = "aarch64", not(any(target_feature = "avx2", target_feature = "avx512f"))))]
pub const LANES_F32: usize = 4;

#[cfg(not(any(
    target_feature = "avx2",
    target_feature = "avx512f",
    target_arch = "aarch64"
)))]
pub const LANES_F32: usize = 4;
impl<const NI: usize,const NO:usize> DeviceFeatureTransform<f32,Arr2<f32,NI,NO>,Arr<f32,NO>,NI,NO> for DeviceCpu<f32>
    where [(); NO*2]: {

    type Output = Arr<f32,{NO*2}>;
    type BatchOutput = SerializedVec<f32,Arr<f32,{NO*2}>>;
    #[inline]
    fn forward_feature_transform<'a>(&self,bias:&Arr<f32,NO>,units:&Arr2<f32,NI,NO>,input:HalfKPView<'a,NI>)
        -> Result<Arr<f32,{NO*2}>,EvaluateError> {
        let mut result = [0.0;NO*2];

        let mut oi = 0;

        for (i,indexes) in input.iter().enumerate() {
            while oi + LANES_F32 <= NO * (i + 1) {
                let mut acc = Simd::<f32,LANES_F32>::splat(0.0);

                for index in indexes.iter() {
                    assert!(*index < NI,"{} >= {}",*index,NI);
                    units.iter().nth(*index).map(|w| {
                        let w_row = &w[(oi - NO * i)..];
                        let wv = Simd::<f32,LANES_F32>::from_slice(&w_row[..LANES_F32]);

                        acc += wv;
                    });
                }

                let bias = bias.as_raw_slice();
                let bias = &bias[(oi - NO * i)..];

                acc += Simd::<f32,LANES_F32>::from_slice(&bias[..LANES_F32]);

                acc.copy_to_slice(&mut result[(oi)..(oi + LANES_F32)]);

                oi += LANES_F32;
            }

            if NO % LANES_F32 > 0 {
                let offset = NO / LANES_F32 * LANES_F32 + (NO * i);

                for oi in offset..(NO * (i + 1)){
                    let mut acc = 0.;

                    for index in indexes.iter() {
                        assert!(*index < NI,"{} >= {}",*index,NI);
                        units.iter().nth(*index).map(|w| {
                            acc += w[oi - NO * i];
                        });
                    }

                    result[oi] += bias[oi - (NO * i)];
                }
            }

            oi = NO;
        }

        Ok(Arr::from(result))
    }

    #[inline]
    fn backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPView<'a,NI>,loss:&'a Arr<f32,{NO*2}>) -> Result<Arr2<f32,NI,NO>,TrainingError> {
        let mut acc = Arr2::<f32,NI,NO>::new();

        let (sl,ol) = loss.split_at(NO);

        let sl = <&[f32;NO]>::try_from(sl)?;
        let ol = <&[f32;NO]>::try_from(ol)?;

        let input = input.to_vec::<f32>();

        let (si,oi) = input.split_at(NI);

        for (input,loss) in [si,oi].into_iter().zip([sl,ol].into_iter()){
            for (&input,mut acc) in input.iter().zip(acc.iter_mut()) {
                for (&loss,acc) in loss.iter().zip(acc.iter_mut()) {
                    *acc += input * loss;
                }
            }
        }

        Ok(acc)
    }

    #[inline]
    fn backward_feature_transform_bias_gradient<'a>(&self,loss:&'a Arr<f32,{NO*2}>) -> Result<Arr<f32,NO>,TrainingError> {
        let mut acc = Arr::<f32,NO>::new();

        {
            let (sl,ol) = loss.as_raw_slice().split_at(NO);

            for (acc,s) in acc.iter_mut().zip(sl.iter()) {
                *acc += *s;
            }

            for (acc,o) in acc.iter_mut().zip(ol.iter()) {
                *acc += *o;
            }        
        }

        Ok(acc)
    }

    #[inline]
    fn batch_forward_feature_transform<'a>(&self,bias:&Arr<f32,NO>,units:&Arr2<f32,NI,NO>,input:HalfKPListView<'a,NI>)
         -> Result<SerializedVec<f32,Arr<f32,{NO*2}>>,TrainingError> {
        
        Ok(<&'a Vec<HalfKP<NI>>>::from(input).par_iter().map(|input| {
            self.forward_feature_transform(bias, units, input.into())
        }).collect::<Result<Vec<Arr<f32,{NO*2}>>,EvaluateError>>()?.into())
    }

    #[inline]
    fn batch_backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPListView<'a,NI>,loss:&'a SerializedVec<f32,Arr<f32,{NO*2}>>)
        -> Result<Arr2<f32,NI,NO>,TrainingError> {

        <&'a Vec<HalfKP<NI>>>::from(input).par_iter().zip(loss.par_iter()).map(|(i,loss)| {
            let mut acc = Arr2::<f32,NI,NO>::new();

            let (sl,ol) = loss.split_at(NO);

            let sl = <&[f32;NO]>::try_from(sl)?;
            let ol = <&[f32;NO]>::try_from(ol)?;

            let input = i.to_vec::<f32>();

            let (si,oi) = input.split_at(NI);

            for (input,loss) in [si,oi].into_iter()
                .zip([sl,ol].into_iter()){
                for (&input,mut acc) in input.iter().zip(acc.iter_mut()) {
                    for (&loss,acc) in loss.iter().zip(acc.iter_mut()) {
                        *acc += input * loss;
                    }
                }
            }

            Ok(acc)
        }).reduce(|| Ok(Arr2::new()), | acc, g | {
            acc.and_then(| mut acc | g.and_then(|g| {
                for (mut acc, g) in acc.iter_mut().zip(g.iter()) {
                    for (acc, &g) in acc.iter_mut().zip(g.iter()) {
                        *acc += g;
                    }
                }

                Ok(acc)
            }))
        })
    }

    #[inline]
    fn batch_feature_transform_bias_gradient<'a>(&self,loss:&'a SerializedVec<f32,Arr<f32,{NO*2}>>) -> Result<Arr<f32,NO>,TrainingError> {
        let g = loss.par_iter().fold(|| Arr::<f32,{NO*2}>::new(), | mut acc, loss | {
            for (acc,&loss) in acc.iter_mut().zip(loss.iter()) {
                *acc += loss;
            }

            acc
        }).reduce(|| Arr::new(), | mut acc, g | {
            for (acc,&g) in acc.iter_mut().zip(g.iter()) {
                *acc += g;
            }

            acc
        });

        let mut acc = Arr::<f32,NO>::new();

        {
            let (sl,ol) = g.as_raw_slice().split_at(NO);

            for (acc,s) in acc.iter_mut().zip(sl.iter()) {
                *acc += *s;
            }

            for (acc,o) in acc.iter_mut().zip(ol.iter()) {
                *acc += *o;
            }        
        }

        Ok(acc)
    }
}
