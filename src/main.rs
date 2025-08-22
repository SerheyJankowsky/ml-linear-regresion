use crate::models::LinearRegression;

mod algoritms;
mod math;
mod models;

fn main() {
    let sample: Vec<(f64, f64)> = vec![
        (1.0, 4000.0),
        (2.0, 5000.0),
        (3.0, 10000.0),
        (4.0, 15000.0),
        (5.0, 20000.0),
        (6.0, 25000.0),
        (7.0, 30000.0),
        (8.0, 35000.0),
        (9.0, 40000.0),
        (10.0, 45000.0),
        (11.0, 50000.0),
        (12.0, 55000.0),
        (13.0, 60000.0),
        (14.0, 65000.0),
        (15.0, 70000.0),
        (16.0, 75000.0),
        (17.0, 80000.0),
        (18.0, 85000.0),
        (19.0, 90000.0),
        (20.0, 95000.0),
    ];
    let mut model = LinearRegression::new(0.0, 0.0, &sample);
    model.train(0.1, 1_000_000, Some(1e-5), Some(1000));
    let prediction_result = model.get_denormilize_predict(13.0);
    println!("Prediction result: {}", prediction_result);
}
