use std::convert::Infallible;

use arithmetic_coding::{Decoder, Encoder, Model};
use bitstream_io::{BigEndian, BitReader, BitWrite, BitWriter};
use candle_core::{Device, Tensor};

pub struct LlmModel<'a> {
    model: &'a crate::Model,
    ctxt: Vec<u32>,
    tokens_count: usize,
    input_len: usize,
}
impl<'a> LlmModel<'a> {
    pub(crate) fn new(len: usize, model: &'a crate::Model) -> Self {
        Self {
            model,
            ctxt: vec!(),
            tokens_count: 0,
            input_len: len,
        }
    }

    fn prob_list(&self) -> anyhow::Result<()> {
        let ctxt = &self.ctxt[..];
        let input = Tensor::new(ctxt, &Device::Cpu)?.unsqueeze(0)?;
        let logits = self.model.forward(&input, 0, &mut cache)?;
        let logits = logits.i((0, logits.dim(1)? - 1))?;
        Ok(())
        
    }
}

#[derive(Debug)]
pub struct Token(pub u32);

impl Model for LlmModel<'_> {
    type Symbol = Token;

    type ValueError = Infallible;

    type B = u64;

    fn probability(
        &self,
        symbol: Option<&Self::Symbol>,
    ) -> Result<std::ops::Range<Self::B>, Self::ValueError> {
        let Some(symbol) = symbol else {
            if self.tokens_count == self.input_len {
                return Ok(0..self.max_denominator());
            } else {
                unreachable!()
            }
        };
        if self.tokens_count < 20000000 {
            let s = symbol.0 as u64;
            return Ok(s * 100..s * 100 + 100)
        }
        Ok(2..7)
    }

    fn max_denominator(&self) -> Self::B {
        1 << 28
    }

    fn symbol(&self, value: Self::B) -> Option<Self::Symbol> {
        if self.tokens_count == self.input_len {
            return None;
        }
        if self.tokens_count < 20000000 {
            return Some(Token(value as u32 / 100));
        }
        todo!()
    }
    
    fn denominator(&self) -> Self::B {
        self.max_denominator()
    }
    
    fn update(&mut self, symbol: Option<&Self::Symbol>) {
        self.tokens_count += 1;
    }
}

pub fn encode<M, I>(model: M, input: I) -> Vec<u8>
where
    M: Model,
    I: IntoIterator<Item = M::Symbol>,
{
    let mut bitwriter = BitWriter::endian(Vec::new(), BigEndian);
    let mut encoder = Encoder::new(model, &mut bitwriter);

    encoder.encode_all(input).unwrap();
    bitwriter.byte_align().unwrap();

    bitwriter.into_writer()
}

pub fn decode<M>(model: M, buffer: &[u8]) -> Vec<M::Symbol>
where
    M: Model,
{
    let bitreader = BitReader::endian(buffer, BigEndian);
    let mut decoder = Decoder::new(model, bitreader);
    decoder.decode_all().map(Result::unwrap).collect()
}
