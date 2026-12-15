//! Extended maximum-likelihood fits and sWeights for parametric component PDFs.

mod fit;
mod python;

pub use fit::{
    EvaluationCounts, FitResult, NllGradient, ParametricPdf, SPlotConfig, SPlotError, SPlotResult,
    ShapeParameter, ShapeParameters, splot, splot_from_fit, splot_with_gradient,
};
