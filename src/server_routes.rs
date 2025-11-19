use rand::Rng;
use rocket::{State, fs::NamedFile, get, serde::json::Json};

use crate::{DataFrame, Manager, headset};

// i wrote all these forever ago
// idk how shit they are

#[get("/", format = "text/html")]
pub async fn index() -> Result<NamedFile, std::io::Error> {
    NamedFile::open("static/index.html").await
}

#[get("/graph-raw", format = "text/html")]
pub async fn graph() -> Result<NamedFile, std::io::Error> {
    NamedFile::open("static/graph.html").await
}

#[get("/graph-predict", format = "text/html")]
pub async fn graph_predict() -> Result<NamedFile, std::io::Error> {
    NamedFile::open("static/graph-predict.html").await
}

#[get("/error", format = "text/html")]
pub async fn error() -> Result<NamedFile, std::io::Error> {
    NamedFile::open("static/error.html").await
}

#[get("/scramble-demo", format = "text/html")]
pub async fn scramble_demo_path() -> Result<NamedFile, std::io::Error> {
    NamedFile::open("static/scramble.html").await
}

#[get("/raw-data")]
pub async fn raw_data(state: &State<Manager>) -> Json<DataFrame> {
    let mut frame_index = state.frame_index.lock().await;

    let data: Vec<i64> = if !state.config.generate_fake_data {
        let data_raw = headset::get_frame(&state.socket, &state.config).await;

        let s = std::str::from_utf8(&data_raw).expect("Invalid UTF-8");

        s.split(',')
            .map(|v| v.trim().parse::<i64>().expect("Invalid number"))
            .collect::<Vec<i64>>()
            .into_iter()
            .rev()
            .take(11)
            .collect::<Vec<i64>>()
            .into_iter()
            .rev()
            .collect()
    } else {
        let mut rng = rand::rng();

        let mut data = Vec::with_capacity(12);

        data.push(*frame_index);

        // Meditation and attention
        for _ in 0..2 {
            data.push(rng.random_range(0..=100));
        }

        // Remaining elements: random 0-10000
        for _ in 0..9 {
            data.push(rng.random_range(0..=10000));
        }
        data
    };

    *frame_index += 1;

    Json(DataFrame {
        index: *frame_index,
        strength: data[0],
        attention: data[1],
        meditation: data[2],
        delta: data[3],
        theta: data[4],
        low_alpha: data[5],
        high_alpha: data[6],
        low_beta: data[7],
        high_beta: data[8],
        low_gamma: data[9],
        high_gamma: data[10],
        predict_1: None,
        predict_2: None,
        predict_3: None,
        predict_4: None,
    })
    // let prediction = headset::use_model(state.McscConfig, raw_data);
}

#[get("/data-predict")]
pub async fn predict_data(state: &State<Manager>) -> Json<DataFrame> {
    let mut frame_index = state.frame_index.lock().await;

    let mut prediction: ((i64, i64), (i64, i64));

    let data: Vec<i64> = if !state.config.generate_fake_data {
        let data_raw = headset::get_frame(&state.socket, &state.config).await;

        let s = std::str::from_utf8(&data_raw).expect("Invalid UTF-8");

        *frame_index += 1;

        // overwrite if onnx is enabled idk
        prediction = headset::use_model(&state.config, Some(&data_raw))
            .await
            .unwrap();

        let ((a_id, a_score), (b_id, b_score)) = prediction;

        prediction = if a_id <= b_id {
            ((a_id, a_score), (b_id, b_score))
        } else {
            ((b_id, b_score), (a_id, a_score))
        };
        s.split(',')
            .map(|v| v.trim().parse::<i64>().expect("Invalid number"))
            .collect::<Vec<i64>>()
            .into_iter()
            .rev()
            .take(11)
            .collect::<Vec<i64>>()
            .into_iter()
            .rev()
            .collect()
    } else {
        let mut rng = rand::rng();

        let mut data = Vec::with_capacity(12);

        data.push(*frame_index);

        // Meditation and attention
        for _ in 0..2 {
            data.push(rng.random_range(0..=100));
        }

        // Remaining elements: random 0-10000
        for _ in 0..9 {
            data.push(rng.random_range(0..=10000));
        }

        prediction = (
            (0, rng.random_range(0..=100)),
            (1, rng.random_range(0..=100)),
        );
        data
    };

    *frame_index += 1;

    Json(DataFrame {
        index: *frame_index,
        strength: data[0],
        attention: data[1],
        meditation: data[2],
        delta: data[3],
        theta: data[4],
        low_alpha: data[5],
        high_alpha: data[6],
        low_beta: data[7],
        high_beta: data[8],
        low_gamma: data[9],
        high_gamma: data[10],
        predict_1: Some(prediction.0.1),
        predict_2: Some(prediction.1.1),
        predict_3: None,
        predict_4: None,
    })
}

#[get("/current-model-name")]
pub fn current_model(state: &State<Manager>) -> String {
    state.config.onnx_path.clone()
}
