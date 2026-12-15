use ganesh::algorithms::gradient::{
    GradientStatus, LBFGSB, LBFGSBConfig, LBFGSBFTerminator, LBFGSBGTerminator,
    LBFGSBInfNormGTerminator,
};
use ganesh::core::{Callbacks, Matrix, MaxSteps, Uncertainty, Vector};
use ganesh::error::GaneshError;
use ganesh::traits::{Algorithm, CostFunction, Gradient, Objective};
use std::collections::BTreeMap;
use thiserror::Error;

/// Shape-parameter values keyed by their user-defined names.
///
/// The map is ordered by name for deterministic iteration. PDF implementations
/// should access values by name, for example `parameters["mean"]`.
pub type ShapeParameters = BTreeMap<String, f64>;

/// Gradient of the full weighted extended negative log likelihood.
///
/// Inputs and outputs follow PDF order for yields, then declaration order for
/// shapes. Capture the data and any event weights in the callback.
pub type NllGradient<'a> = dyn Fn(&[f64]) -> Result<Vec<f64>, SPlotError> + Send + Sync + 'a;

/// Optimizer-independent values at an already fitted point.
#[derive(Clone, Debug)]
pub struct FitResult {
    /// Component yields in PDF order, in the same units as the event weights.
    pub yields: Vec<f64>,
    /// Named shape values in the order used by the gradient and joint covariance.
    pub shape_parameters: Vec<(String, f64)>,
}

/// A normalized component probability density that depends on a shared set of
/// shape parameters.
///
/// Every component receives the same shape-parameter map, allowing individual
/// parameters to be shared by any subset of the component PDFs.
pub trait ParametricPdf: Send + Sync {
    /// Evaluates the PDF for one event at the supplied shape-parameter values.
    ///
    /// Implementations must return a finite, nonnegative density.
    fn evaluate(
        &self,
        event: &[f64],
        shape_parameters: &ShapeParameters,
    ) -> Result<f64, SPlotError>;

    /// Evaluates the PDF for a batch of events.
    ///
    /// The default implementation preserves scalar PDF implementations. Native
    /// and language-binding adapters should override this method when they can
    /// evaluate a complete batch without per-event synchronization or FFI.
    fn evaluate_batch(
        &self,
        events: &[Vec<f64>],
        shape_parameters: &ShapeParameters,
    ) -> Result<Vec<f64>, SPlotError> {
        events
            .iter()
            .map(|event| self.evaluate(event, shape_parameters))
            .collect()
    }
}

impl<F> ParametricPdf for F
where
    F: Fn(&[f64], &ShapeParameters) -> f64 + Send + Sync,
{
    fn evaluate(
        &self,
        event: &[f64],
        shape_parameters: &ShapeParameters,
    ) -> Result<f64, SPlotError> {
        Ok(self(event, shape_parameters))
    }
}

/// Describes one scalar shape parameter in the joint likelihood fit.
///
/// Parameter names must be unique. Bounds may be infinite, but the initial
/// value must be finite and lie within the configured interval.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeParameter {
    /// Human-readable name used to identify the parameter.
    pub name: String,
    /// Starting value supplied to the optimizer.
    pub initial: f64,
    /// Lower optimizer bound.
    pub lower: f64,
    /// Upper optimizer bound.
    pub upper: f64,
}

impl ShapeParameter {
    /// Creates an unconstrained shape parameter with the given initial value.
    ///
    /// The parameter initially has bounds of negative and positive infinity.
    pub fn new(name: impl Into<String>, initial: f64) -> Result<Self, SPlotError> {
        let name = name.into();
        if name.is_empty() || !initial.is_finite() {
            return Err(SPlotError::InvalidInput(
                "shape parameter has an invalid name or initial value".into(),
            ));
        }
        Ok(Self {
            name,
            initial,
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
        })
    }

    /// Assigns lower and upper bounds to this parameter.
    ///
    /// The lower bound must be strictly smaller than the upper bound, and the
    /// initial value must lie within the resulting interval.
    pub fn with_bounds(mut self, lower: f64, upper: f64) -> Result<Self, SPlotError> {
        if lower >= upper {
            return Err(SPlotError::InvalidInput(format!(
                "lower bound must be strictly less than upper bound: lower={lower}, upper={upper}"
            )));
        }
        if lower.is_nan() || upper.is_nan() {
            return Err(SPlotError::InvalidInput(format!(
                "lower or upper bound is NaN: lower={lower}, upper={upper}"
            )));
        }
        if self.initial < lower || self.initial > upper {
            return Err(SPlotError::InvalidInput(format!(
                "bounds must contain initial value: initial={}, bounds=({}, {})",
                self.initial, lower, upper
            )));
        }
        self.lower = lower;
        self.upper = upper;
        Ok(self)
    }
}

/// Configures the joint yield-and-shape fit and subsequent sWeight calculation.
#[derive(Clone, Debug)]
pub struct SPlotConfig {
    /// Initial values for the component yields.
    ///
    /// The vector must contain one nonnegative value per PDF and have a
    /// positive sum. When omitted, all components receive equal initial yields
    /// whose sum equals the sum of the event weights.
    pub initial_yields: Option<Vec<f64>>,

    /// Optional signed weight for each input event.
    ///
    /// These weights are applied consistently in the likelihood, yield
    /// information matrix, and final sWeights. When omitted, every event has
    /// unit weight.
    pub event_weights: Option<Vec<f64>>,

    /// Maximum number of optimizer steps.
    ///
    /// A value of `None` disables the explicit step limit.
    pub max_steps: Option<usize>,

    /// Absolute convergence tolerance used by the objective and gradient
    /// terminators.
    ///
    /// This value must be finite and strictly positive.
    pub tolerance: f64,
}

impl Default for SPlotConfig {
    fn default() -> Self {
        Self {
            initial_yields: None,
            event_weights: None,
            max_steps: Some(1_000),
            tolerance: 1e-8,
        }
    }
}

/// Counts objective, gradient, and Hessian evaluations performed by the
/// optimizer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvaluationCounts {
    /// Number of objective-function evaluations.
    pub objective: usize,
    /// Number of gradient evaluations.
    pub gradient: usize,
    /// Number of Hessian evaluations.
    pub hessian: usize,
}

/// Contains the joint fit result and the sWeights evaluated at its optimum.
///
/// Yields and shape parameters come from one joint optimization. The sPlot
/// yield covariance is then constructed from the event-summed yield
/// information matrix without performing another fit.
#[derive(Clone, Debug)]
pub struct SPlotResult {
    /// Fitted component yields, ordered as the input PDFs.
    pub yields: Vec<f64>,

    /// Yield uncertainties reported by the joint optimizer
    /// covariance ([`Self::fit_covariance`]).
    pub yield_errors: Vec<f64>,

    /// Event-summed sPlot covariance matrix for the component yields.
    ///
    /// Shape parameters are held at their fitted values while this matrix is
    /// constructed.
    pub covariance: Vec<Vec<f64>>,

    /// Per-event sWeights.
    ///
    /// The outer vector follows event order, while each inner vector follows
    /// component order.
    pub sweights: Vec<Vec<f64>>,

    /// Fitted shape-parameter values keyed by parameter name.
    pub shape_parameters: ShapeParameters,

    /// Shape-parameter uncertainties reported by the joint optimizer
    /// covariance ([`Self::fit_covariance`]).
    pub shape_errors: ShapeParameters,

    /// Full covariance matrix from the joint fit.
    ///
    /// Rows and columns are ordered as all component yields followed by all
    /// shape parameters. If ganesh cannot estimate a full-rank joint covariance,
    /// this matrix and both sets of parameter errors contain NaN. The sPlot
    /// yield covariance is computed independently.
    pub fit_covariance: Vec<Vec<f64>>,

    /// Minimum joint negative log-likelihood value.
    pub minimum_nll: f64,

    /// Whether the optimizer reported convergence or an external fit was evaluated successfully.
    pub success: bool,

    /// Human-readable optimizer termination message.
    pub message: String,

    /// Objective, gradient, and Hessian evaluation counts.
    pub evaluations: EvaluationCounts,
}

/// An error produced while validating inputs, evaluating PDFs, fitting the
/// likelihood, or constructing the sPlot covariance.
#[derive(Debug, Error)]
pub enum SPlotError {
    /// The supplied data, parameters, weights, or configuration are invalid.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A component PDF failed or returned an invalid density.
    #[error("PDF evaluation failed: {0}")]
    PdfEvaluation(String),

    /// The likelihood or optimizer encountered a numerical failure.
    #[error("optimization failed: {0}")]
    Optimization(String),

    /// The yield information matrix could not produce a valid covariance.
    #[error("singular yield covariance: {0}")]
    SingularCovariance(String),

    /// An error propagated from the ganesh optimization library.
    #[error(transparent)]
    Ganesh(#[from] GaneshError),
}

struct JointLikelihood<'a> {
    gradient: Option<&'a NllGradient<'a>>,
    data: &'a [Vec<f64>],
    pdfs: &'a [&'a dyn ParametricPdf],
    shape_parameter_names: Vec<String>,
    event_weights: &'a [f64],
    n_components: usize,
}

#[derive(Clone, Debug)]
struct EvaluatedModel {
    pdf_values: Vec<f64>,
    event_weights: Vec<f64>,
    n_events: usize,
    n_components: usize,
}

impl<'a> JointLikelihood<'a> {
    fn new(
        data: &'a [Vec<f64>],
        pdfs: &'a [&'a dyn ParametricPdf],
        shape_parameters: &[ShapeParameter],
        event_weights: &'a [f64],
        gradient: Option<&'a NllGradient<'a>>,
    ) -> Self {
        Self {
            data,
            pdfs,
            shape_parameter_names: shape_parameters.iter().map(|p| p.name.clone()).collect(),
            event_weights,
            n_components: pdfs.len(),
            gradient,
        }
    }

    fn named_shape_parameters(&self, values: &[f64]) -> ShapeParameters {
        self.shape_parameter_names
            .iter()
            .cloned()
            .zip(values.iter().copied())
            .collect()
    }

    fn evaluate_model(&self, shape_parameters: &[f64]) -> Result<EvaluatedModel, SPlotError> {
        let shape_parameters = self.named_shape_parameters(shape_parameters);
        let component_values = self.evaluate_pdf_values(&shape_parameters)?;
        let mut pdf_values = Vec::with_capacity(self.data.len() * self.n_components);
        for event in 0..self.data.len() {
            pdf_values.extend(component_values.iter().map(|values| values[event]));
        }

        Ok(EvaluatedModel {
            pdf_values,
            event_weights: self.event_weights.to_vec(),
            n_events: self.data.len(),
            n_components: self.n_components,
        })
    }

    fn evaluate_pdf_values(
        &self,
        shape_parameters: &ShapeParameters,
    ) -> Result<Vec<Vec<f64>>, SPlotError> {
        let mut component_values = Vec::with_capacity(self.n_components);
        for (component, pdf) in self.pdfs.iter().enumerate() {
            let values = pdf.evaluate_batch(self.data, shape_parameters)?;
            if values.len() != self.data.len() {
                return Err(SPlotError::PdfEvaluation(format!(
                    "PDF {component} returned {} values, expected {}",
                    values.len(),
                    self.data.len()
                )));
            }
            for (event, value) in values.iter().enumerate() {
                if !value.is_finite() || *value < 0.0 {
                    return Err(SPlotError::PdfEvaluation(format!(
                        "PDF {component} returned an invalid value for event {event}"
                    )));
                }
            }
            component_values.push(values);
        }
        for event in 0..self.data.len() {
            if component_values.iter().all(|values| values[event] == 0.0) {
                return Err(SPlotError::PdfEvaluation(format!(
                    "all PDFs are zero for event {event}"
                )));
            }
        }
        Ok(component_values)
    }
}

impl CostFunction<f64, ganesh::NalgebraProvider, (), SPlotError> for JointLikelihood<'_> {
    fn evaluate(&self, parameters: &Vector<f64>, _: &()) -> Result<f64, SPlotError> {
        let parameter_values = parameters.to_vec();
        let shape_parameters = self.named_shape_parameters(&parameter_values[self.n_components..]);
        let component_values = self.evaluate_pdf_values(&shape_parameters)?;

        let mut nll: f64 = (0..self.n_components)
            .map(|component| parameters.get(component))
            .sum();

        for event_index in 0..self.data.len() {
            let denominator: f64 = component_values
                .iter()
                .enumerate()
                .map(|(component, values)| parameters.get(component) * values[event_index])
                .sum();

            if !denominator.is_finite() {
                return Err(SPlotError::Optimization(format!(
                    "mixture density is not finite for event {event_index}"
                )));
            }

            // Protect the logarithm against floating-point underflow.
            let safe_denominator = denominator.max(1e-300);

            nll -= self.event_weights[event_index] * safe_denominator.ln();
        }

        if !nll.is_finite() {
            return Err(SPlotError::Optimization(
                "negative log-likelihood is not finite".into(),
            ));
        }

        Ok(nll)
    }
}

impl Gradient<f64, ganesh::NalgebraProvider, (), SPlotError> for JointLikelihood<'_> {
    fn gradient(&self, x: &Vector<f64>, args: &()) -> Result<Vector<f64>, SPlotError> {
        let Some(gradient) = self.gradient else {
            return Objective::try_new(|point, args| self.evaluate(point, args)).gradient(x, args);
        };
        let values = gradient(&x.to_vec())?;
        if values.len() != x.len() || values.iter().any(|v| !v.is_finite()) {
            return Err(SPlotError::InvalidInput(format!(
                "gradient must return {} finite values, got {values:?}",
                x.len()
            )));
        }
        Ok(Vector::from_vec(values))
    }
}

impl EvaluatedModel {
    fn denominator(&self, event: usize, yields: &[f64]) -> f64 {
        let offset = event * self.n_components;

        (0..self.n_components)
            .map(|component| yields[component] * self.pdf_values[offset + component])
            .sum()
    }

    fn yield_information(&self, yields: &[f64]) -> Result<(Matrix<f64>, f64), SPlotError> {
        let mut nll = yields.iter().sum::<f64>();
        let mut information = Matrix::zeros(self.n_components, self.n_components);

        for event in 0..self.n_events {
            let denominator = self.denominator(event, yields);

            if !denominator.is_finite() || denominator <= 0.0 {
                return Err(SPlotError::Optimization(format!(
                    "mixture density is not positive for event {event}"
                )));
            }

            let offset = event * self.n_components;
            let denominator_squared = denominator * denominator;
            let event_weight = self.event_weights[event];
            nll -= event_weight * denominator.ln();

            for row in 0..self.n_components {
                for column in 0..self.n_components {
                    let value = information.get(row, column)
                        + event_weight
                            * self.pdf_values[offset + row]
                            * self.pdf_values[offset + column]
                            / denominator_squared;

                    information.set(row, column, value);
                }
            }
        }

        if !nll.is_finite() {
            return Err(SPlotError::Optimization(
                "negative log-likelihood is not finite".into(),
            ));
        }
        Ok((information, nll))
    }

    fn calculate_sweights(
        &self,
        yields: &[f64],
        covariance: &Matrix<f64>,
    ) -> Result<Vec<Vec<f64>>, SPlotError> {
        let mut sweights = vec![vec![0.0; self.n_components]; self.n_events];

        for (event, event_sweights) in sweights.iter_mut().enumerate() {
            let denominator = self.denominator(event, yields);

            if !denominator.is_finite() || denominator <= 0.0 {
                return Err(SPlotError::Optimization(format!(
                    "mixture density is not positive for event {event}"
                )));
            }

            let offset = event * self.n_components;

            for (component, sweight) in event_sweights.iter_mut().enumerate() {
                let numerator: f64 = (0..self.n_components)
                    .map(|column| {
                        covariance.get(component, column) * self.pdf_values[offset + column]
                    })
                    .sum();

                *sweight = self.event_weights[event] * numerator / denominator;
            }
        }

        Ok(sweights)
    }
}

fn validate_inputs(
    data: &[Vec<f64>],
    pdfs: &[&dyn ParametricPdf],
    shape_parameters: &[ShapeParameter],
    config: &SPlotConfig,
) -> Result<(Vec<f64>, Vec<f64>), SPlotError> {
    if data.is_empty() {
        return Err(SPlotError::InvalidInput("data must not be empty".into()));
    }

    if pdfs.is_empty() {
        return Err(SPlotError::InvalidInput(
            "at least one PDF is required".into(),
        ));
    }

    let dimension = data[0].len();

    if dimension == 0 || data.iter().any(|event| event.len() != dimension) {
        return Err(SPlotError::InvalidInput(
            "events must have one consistent, nonzero dimension".into(),
        ));
    }

    if data.iter().flatten().any(|value| !value.is_finite()) {
        return Err(SPlotError::InvalidInput(
            "event coordinates must be finite".into(),
        ));
    }

    if config.max_steps == Some(0) {
        return Err(SPlotError::InvalidInput(
            "max_steps must be positive".into(),
        ));
    }

    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(SPlotError::InvalidInput(
            "tolerance must be finite and positive".into(),
        ));
    }

    let event_weights = match &config.event_weights {
        Some(weights) => {
            if weights.len() != data.len() {
                return Err(SPlotError::InvalidInput(format!(
                    "event_weights has length {}, expected {}",
                    weights.len(),
                    data.len()
                )));
            }

            if weights.iter().any(|weight| !weight.is_finite()) {
                return Err(SPlotError::InvalidInput(
                    "event weights must be finite".into(),
                ));
            }

            weights.clone()
        }
        None => vec![1.0; data.len()],
    };

    for (index, parameter) in shape_parameters.iter().enumerate() {
        if shape_parameters[..index]
            .iter()
            .any(|other| other.name == parameter.name)
        {
            return Err(SPlotError::InvalidInput(format!(
                "shape parameter name {:?} is duplicated",
                parameter.name
            )));
        }
    }

    let initial_yields = config.initial_yields.clone().unwrap_or_else(|| {
        let total_weight = event_weights.iter().sum::<f64>();
        vec![total_weight / pdfs.len() as f64; pdfs.len()]
    });

    if initial_yields.len() != pdfs.len()
        || initial_yields
            .iter()
            .any(|yield_| !yield_.is_finite() || *yield_ < 0.0)
        || initial_yields.iter().sum::<f64>() <= 0.0
    {
        return Err(SPlotError::InvalidInput(
            "initial_yields must match the PDFs, be finite and nonnegative, \
             and have positive sum"
                .into(),
        ));
    }

    Ok((initial_yields, event_weights))
}

fn covariance_is_valid(
    information: &Matrix<f64>,
    covariance: &Matrix<f64>,
    tolerance: f64,
) -> bool {
    let dimension = information.rows();
    let residual_tolerance = (10.0 * tolerance).max(1e-8);

    for row in 0..dimension {
        for column in 0..dimension {
            let product: f64 = (0..dimension)
                .map(|index| information.get(row, index) * covariance.get(index, column))
                .sum();

            let expected = if row == column { 1.0 } else { 0.0 };

            if !product.is_finite() || (product - expected).abs() > residual_tolerance {
                return false;
            }
        }
    }

    true
}

/// Fits component yields and shared shape parameters in a single joint
/// extended-likelihood optimization, then computes sWeights at the fitted
/// point.
///
/// Each PDF receives the complete shape-parameter map, allowing parameters
/// to be shared across arbitrary subsets of components. After the fit, the
/// PDFs are evaluated at the fitted shape values and the yield-only information
/// matrix is inverted to obtain the sPlot covariance. No secondary yield fit is
/// performed.
///
/// # Parameters
///
/// - `data`: Event vectors. Every event must have the same nonzero dimension
///   and contain only finite coordinates.
/// - `pdfs`: Normalized component PDFs.
/// - `shape_parameters`: Shared shape-parameter declarations. Their order sets
///   the shape-parameter axes in [`SPlotResult::fit_covariance`], while PDFs
///   access their current values by name.
/// - `config`: Initial yields, event weights, and optimizer controls.
///
/// # Errors
///
/// Returns [`SPlotError::InvalidInput`] for malformed inputs,
/// [`SPlotError::PdfEvaluation`] for invalid PDF values,
/// [`SPlotError::Optimization`] for numerical fit failures, or
/// [`SPlotError::SingularCovariance`] when the component yields are not
/// independently identifiable.
pub fn splot(
    data: &[Vec<f64>],
    pdfs: &[&dyn ParametricPdf],
    shape_parameters: &[ShapeParameter],
    config: SPlotConfig,
) -> Result<SPlotResult, SPlotError> {
    splot_with_gradient(data, pdfs, shape_parameters, config, None)
}

/// Run [`splot`] with an optional analytic [`NllGradient`].
///
/// Omitting the callback retains ganesh's central finite differences.
///
/// # Errors
///
/// As for [`splot`], plus callback errors, missing entries and nonfinite derivatives.
pub fn splot_with_gradient(
    data: &[Vec<f64>],
    pdfs: &[&dyn ParametricPdf],
    shape_parameters: &[ShapeParameter],
    config: SPlotConfig,
    gradient: Option<&NllGradient<'_>>,
) -> Result<SPlotResult, SPlotError> {
    let (mut initial_yields, event_weights) =
        validate_inputs(data, pdfs, shape_parameters, &config)?;

    // At a stationary yield start, finite-difference noise can send the first
    // line search in a direction that cannot improve the likelihood.
    if shape_parameters.is_empty() && gradient.is_none() {
        let displacement = config.tolerance.sqrt().clamp(1e-6, 0.5);

        for yield_ in &mut initial_yields {
            *yield_ *= 1.0 - displacement;
        }
    }
    // Only optimizer starts must obey the positive lower bound.
    for yield_ in &mut initial_yields {
        *yield_ = yield_.max(f64::EPSILON);
    }

    let mut initial = initial_yields;
    initial.extend(shape_parameters.iter().map(|parameter| parameter.initial));

    let mut bounds = vec![(f64::EPSILON, f64::INFINITY); pdfs.len()];

    bounds.extend(
        shape_parameters
            .iter()
            .map(|parameter| (parameter.lower, parameter.upper)),
    );

    let problem = JointLikelihood::new(data, pdfs, shape_parameters, &event_weights, gradient);

    // Validate PDFs and the mixture at the initial point before optimization.
    problem.evaluate(&Vector::from_vec(initial.clone()), &())?;

    let optimizer_config = LBFGSBConfig::<f64>::default().with_bounds(bounds)?;

    let mut callbacks = Callbacks::empty()
        .with_terminator(LBFGSBFTerminator::new(config.tolerance)?)
        .with_terminator(LBFGSBGTerminator::new(config.tolerance)?)
        .with_terminator(LBFGSBInfNormGTerminator::new(config.tolerance)?);

    if let Some(max_steps) = config.max_steps {
        callbacks = callbacks.with_terminator(MaxSteps(max_steps));
    }

    // The only optimizer invocation.
    let joint = LBFGSB::<f64>::default().process(
        &problem,
        &(),
        Vector::from_vec(initial),
        optimizer_config,
        callbacks,
    )?;

    finish(
        &problem,
        &joint.x.to_vec(),
        joint.covariance(),
        config.tolerance,
        joint.message.success(),
        joint.message.to_string(),
        EvaluationCounts {
            objective: joint.evals.f(),
            gradient: joint.evals.g(),
            hessian: joint.evals.h(),
        },
    )
}

/// Compute sWeights at the supplied fit without optimizing or perturbing its values.
///
/// The caller is responsible for fit convergence and matching the event sample,
/// PDF normalization and weight units. The fixed-shape yield covariance is always
/// computed from the events. With a gradient, the joint covariance is estimated
/// separately by centrally differencing it at the supplied point. Otherwise the
/// joint covariance and joint standard errors are unavailable (NaN).
///
/// # Errors
///
/// Returns an error for malformed inputs, invalid PDFs or gradients, nonpositive
/// mixtures, or singular yield information.
pub fn splot_from_fit(
    data: &[Vec<f64>],
    pdfs: &[&dyn ParametricPdf],
    fit: &FitResult,
    event_weights: Option<Vec<f64>>,
    gradient: Option<&NllGradient<'_>>,
) -> Result<SPlotResult, SPlotError> {
    let shapes = fit
        .shape_parameters
        .iter()
        .map(|(name, value)| ShapeParameter::new(name, *value))
        .collect::<Result<Vec<_>, _>>()?;
    let config = SPlotConfig {
        initial_yields: Some(fit.yields.clone()),
        event_weights,
        ..SPlotConfig::default()
    };
    let (mut parameters, weights) = validate_inputs(data, pdfs, &shapes, &config)?;
    parameters.extend(shapes.iter().map(|p| p.initial));
    let problem = JointLikelihood::new(data, pdfs, &shapes, &weights, gradient);
    // Apply the same curvature and numerical-rank checks as the native optimizer.
    let mut status = GradientStatus::default();
    if gradient.is_some() {
        status.x = Vector::from_vec(parameters.clone());
        status.set_hess(problem.hessian(&status.x, &())?);
    }
    let covariance = match &status.uncertainty {
        Uncertainty::Estimated { covariance, .. } => Some(covariance),
        _ => None,
    };
    finish(
        &problem,
        &parameters,
        covariance,
        config.tolerance,
        true,
        "evaluated supplied fit without optimization".into(),
        EvaluationCounts::default(),
    )
}

// Both entry points use the same event-summed information at fixed shapes.
// The full joint covariance only supplies the reported parameter errors.
fn finish(
    problem: &JointLikelihood<'_>,
    parameters: &[f64],
    joint_covariance: Option<&Matrix<f64>>,
    tolerance: f64,
    success: bool,
    message: String,
    evaluations: EvaluationCounts,
) -> Result<SPlotResult, SPlotError> {
    let n = problem.n_components;
    let (yields, shapes) = parameters.split_at(n);
    let evaluated_model = problem.evaluate_model(shapes)?;

    let (information, minimum_nll) = evaluated_model.yield_information(yields)?;
    let splot_covariance = information.lu_inverse().ok_or_else(|| {
        SPlotError::SingularCovariance(
            "the event-summed yield information matrix is not invertible".into(),
        )
    })?;
    if !covariance_is_valid(&information, &splot_covariance, tolerance) {
        return Err(SPlotError::SingularCovariance(
            "the component PDFs are not independently identifiable".into(),
        ));
    }

    let sweights = evaluated_model.calculate_sweights(yields, &splot_covariance)?;
    let covariance = matrix_rows(Some(&splot_covariance), n);
    let fit_covariance = matrix_rows(joint_covariance, parameters.len());
    let errors: Vec<_> = fit_covariance
        .iter()
        .enumerate()
        .map(|(i, row)| row[i].sqrt())
        .collect();

    Ok(SPlotResult {
        yields: yields.to_vec(),
        yield_errors: errors[..n].to_vec(),
        covariance,
        sweights,
        shape_parameters: problem.named_shape_parameters(shapes),
        shape_errors: problem.named_shape_parameters(&errors[n..]),
        fit_covariance,
        minimum_nll,
        success,
        message,
        evaluations,
    })
}

fn matrix_rows(matrix: Option<&Matrix<f64>>, dimension: usize) -> Vec<Vec<f64>> {
    (0..dimension)
        .map(|row| {
            (0..dimension)
                .map(|col| matrix.map_or(f64::NAN, |m| m.get(row, col)))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn gaussian(mean: f64, sigma: f64) -> impl ParametricPdf {
        move |event: &[f64], _parameters: &ShapeParameters| {
            let z = (event[0] - mean) / sigma;

            (-0.5 * z * z).exp() / (sigma * std::f64::consts::TAU.sqrt())
        }
    }

    struct BatchOnlyPdf {
        batches: AtomicUsize,
    }

    impl ParametricPdf for BatchOnlyPdf {
        fn evaluate(
            &self,
            _event: &[f64],
            _shape_parameters: &ShapeParameters,
        ) -> Result<f64, SPlotError> {
            panic!("scalar evaluation should not be used")
        }

        fn evaluate_batch(
            &self,
            events: &[Vec<f64>],
            _shape_parameters: &ShapeParameters,
        ) -> Result<Vec<f64>, SPlotError> {
            self.batches.fetch_add(1, Ordering::Relaxed);
            Ok(vec![1.0; events.len()])
        }
    }

    #[test]
    fn supplied_fit_evaluates_each_pdf_once_and_keeps_zero_yields() {
        let data = vec![vec![0.0], vec![1.0], vec![2.0]];
        let flat = BatchOnlyPdf {
            batches: AtomicUsize::new(0),
        };
        let signal = gaussian(1.0, 0.3);
        let fit = FitResult {
            yields: vec![3.0, 0.0],
            shape_parameters: vec![],
        };
        let result = splot_from_fit(&data, &[&flat, &signal], &fit, None, None).unwrap();
        assert_eq!(result.yields, fit.yields);
        assert_eq!(result.evaluations, EvaluationCounts::default());
        assert_eq!(flat.batches.load(Ordering::Relaxed), 1);
        assert!(result.fit_covariance[0][0].is_nan());
        assert!(result.covariance[0][0].is_finite());
    }

    #[test]
    fn analytic_gradient_and_external_fit_share_the_same_information() {
        let data = vec![vec![-1.0], vec![0.0], vec![1.0]];
        let pdf = gaussian(0.0, 1.0);
        let calls = AtomicUsize::new(0);
        let gradient = |x: &[f64]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(vec![1.0 - 3.0 / x[0]])
        };
        let config = SPlotConfig {
            initial_yields: Some(vec![2.0]),
            event_weights: Some(vec![2.0, -1.0, 2.0]),
            ..SPlotConfig::default()
        };
        let fitted =
            splot_with_gradient(&data, &[&pdf], &[], config.clone(), Some(&gradient)).unwrap();
        assert!(calls.load(Ordering::Relaxed) > 0);
        assert!((fitted.yields[0] - 3.0).abs() < 1e-5);
        let fit = FitResult {
            yields: fitted.yields.clone(),
            shape_parameters: vec![],
        };
        let result =
            splot_from_fit(&data, &[&pdf], &fit, config.event_weights, Some(&gradient)).unwrap();
        assert_eq!(result.evaluations, EvaluationCounts::default());
        assert_eq!(result.sweights, fitted.sweights);
        assert_eq!(result.covariance, fitted.covariance);
        assert!((result.fit_covariance[0][0] - fitted.fit_covariance[0][0]).abs() < 1e-8);
    }

    #[test]
    fn joint_likelihood_uses_batch_pdf_evaluation() {
        let data = vec![vec![-1.0], vec![0.0], vec![1.0]];
        let pdf = BatchOnlyPdf {
            batches: AtomicUsize::new(0),
        };

        let result = splot(&data, &[&pdf], &[], SPlotConfig::default()).unwrap();

        assert!(result.success);
        assert!(pdf.batches.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn one_component_has_event_count_yield_and_unit_weights() {
        let data = vec![vec![-1.0], vec![0.0], vec![0.5], vec![2.0]];

        let pdf = gaussian(0.0, 1.0);

        let result = splot(&data, &[&pdf], &[], SPlotConfig::default()).unwrap();

        assert!((result.yields[0] - data.len() as f64).abs() < 1e-6);

        assert!((result.covariance[0][0] - data.len() as f64).abs() < 1e-6);

        assert!(
            result
                .sweights
                .iter()
                .all(|weights| (weights[0] - 1.0).abs() < 1e-8)
        );
    }

    #[test]
    fn default_initial_yields_sum_to_event_weight_sum() {
        let data = vec![vec![-1.0], vec![0.0], vec![1.0]];
        let first = gaussian(-1.0, 1.0);
        let second = gaussian(1.0, 1.0);
        let config = SPlotConfig {
            event_weights: Some(vec![0.5, 1.0, 2.0]),
            ..SPlotConfig::default()
        };

        let (initial_yields, _) = validate_inputs(&data, &[&first, &second], &[], &config).unwrap();

        assert_eq!(initial_yields, vec![1.75, 1.75]);
    }

    #[test]
    fn identical_pdfs_are_rejected_as_singular() {
        let data = vec![vec![-1.0], vec![0.0], vec![1.0]];

        let first = gaussian(0.0, 1.0);
        let second = gaussian(0.0, 1.0);

        let error = splot(&data, &[&first, &second], &[], SPlotConfig::default()).unwrap_err();

        assert!(matches!(error, SPlotError::SingularCovariance(_)));
    }

    #[test]
    fn unidentifiable_shape_preserves_sweights_without_inventing_fit_errors() {
        let data = vec![vec![-1.0], vec![0.0], vec![1.0]];
        let pdf = gaussian(0.0, 1.0);
        let unused = ShapeParameter::new("unused", 0.0).unwrap();
        let result = splot(&data, &[&pdf], &[unused], SPlotConfig::default()).unwrap();

        assert!(result.success);
        assert!(result.fit_covariance.iter().flatten().all(|v| v.is_nan()));
        assert!(result.yield_errors[0].is_nan());
        assert!(result.shape_errors["unused"].is_nan());
        assert!((result.covariance[0][0] - 3.0).abs() < 1e-6);
        assert!(result.sweights.iter().all(|w| (w[0] - 1.0).abs() < 1e-8));
    }

    #[test]
    fn two_components_recover_yields_and_sweight_sum_rule() {
        let mut data = Vec::new();

        for index in 0..20 {
            data.push(vec![-2.0 + 0.02 * index as f64]);
        }

        for index in 0..30 {
            data.push(vec![2.0 + 0.02 * index as f64]);
        }

        let first = gaussian(-2.0, 0.4);
        let second = gaussian(2.2, 0.4);

        let result = splot(&data, &[&first, &second], &[], SPlotConfig::default()).unwrap();

        assert!((result.yields[0] - 20.0).abs() < 1e-4);
        assert!((result.yields[1] - 30.0).abs() < 1e-4);
        assert_eq!(result.sweights.len(), data.len());

        for component in 0..2 {
            let weight_sum: f64 = result
                .sweights
                .iter()
                .map(|weights| weights[component])
                .sum();

            assert!((weight_sum - result.yields[component]).abs() < 1e-4);
        }
    }

    #[test]
    fn signed_weights_enter_fit_covariance_and_sweights() {
        let data = vec![vec![-1.0], vec![0.0], vec![1.0]];
        let pdf = gaussian(0.0, 1.0);
        let weights = vec![2.0, -1.0, 2.0];

        let config = SPlotConfig {
            event_weights: Some(weights.clone()),
            ..SPlotConfig::default()
        };

        let result = splot(&data, &[&pdf], &[], config).unwrap();

        assert!((result.yields[0] - 3.0).abs() < 1e-6);
        assert!((result.covariance[0][0] - 3.0).abs() < 1e-6);

        for (event_weights, input_weight) in result.sweights.iter().zip(weights) {
            assert!((event_weights[0] - input_weight).abs() < 1e-6);
        }
    }

    #[test]
    fn joint_fit_estimates_shape_and_uses_same_fit_yield() {
        let data = vec![vec![-2.0], vec![-1.0], vec![0.0], vec![1.0], vec![2.0]];

        let gaussian = |event: &[f64], parameters: &ShapeParameters| {
            let residual = event[0] - parameters["mean"];

            (-0.5 * residual * residual).exp() / std::f64::consts::TAU.sqrt()
        };

        let parameter = ShapeParameter::new("mean", 0.7)
            .unwrap()
            .with_bounds(-5.0, 5.0)
            .unwrap();

        let result = splot(&data, &[&gaussian], &[parameter], SPlotConfig::default()).unwrap();

        assert!(result.shape_parameters["mean"].abs() < 1e-5);

        assert!((result.yields[0] - data.len() as f64).abs() < 1e-6);

        assert!((result.covariance[0][0] - data.len() as f64).abs() < 1e-6);

        assert_eq!(result.fit_covariance.len(), 2);
        assert!((result.yield_errors[0].powi(2) - result.fit_covariance[0][0]).abs() < 1e-10);
        assert!((result.shape_errors["mean"].powi(2) - result.fit_covariance[1][1]).abs() < 1e-10);

        assert!(
            result
                .sweights
                .iter()
                .all(|weights| (weights[0] - 1.0).abs() < 1e-8)
        );
    }

    #[test]
    fn shape_parameter_defaults_to_infinite_bounds() {
        let parameter = ShapeParameter::new("mean", 0.0).unwrap();

        assert_eq!(parameter.lower, f64::NEG_INFINITY);

        assert_eq!(parameter.upper, f64::INFINITY);
    }
}
