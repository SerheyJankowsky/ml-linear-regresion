use crate::math::remainder;

pub fn gradient_descent(
    predicted: &[f64],
    actuals: &[f64],
    x_values: &[f64],
    w: f64,
    b: f64,
    leatning_rate: f64,
) -> (f64, f64) {
    assert_eq!(predicted.len(), actuals.len());

    let n = predicted.len() as f64;

    // reminder
    let remainder = remainder(predicted, actuals);

    // gradients
    let gradient_w = 2.0 / n
        * remainder
            .iter()
            .zip(x_values)
            .map(|(r, x)| (r * x))
            .sum::<f64>();
    let gradient_b = 2.0 / n * remainder.iter().sum::<f64>();

    // new weights and biases
    let new_w = w - leatning_rate * gradient_w;
    let new_b = b - leatning_rate * gradient_b;
    (new_w, new_b)
}
