use std::{fs::File, io::ErrorKind::WouldBlock, path::PathBuf, sync::Arc, thread, time::Duration};

use anyhow::Result;
use csv::StringRecord;
use log::{debug, error, info, warn};

use ndarray::Array;
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Value,
};
use tokio::{net::UdpSocket, sync::Mutex};

use crate::McscConfig;

pub async fn get_frame(socket: &Arc<Mutex<UdpSocket>>, config: &McscConfig) -> Vec<u8> {
    let data;
    let mut buffer = [0_u8; 64];

    let socket = socket.lock().await;

    loop {
        match socket.recv_from(&mut buffer).await {
            Ok(size) => {
                // Send response, indicating we got the packet like a shittier version of tcp
                match socket.send_to(&[0x01], size.1).await {
                    Ok(_) => {}
                    Err(e) => {
                        error!("Failed to send confirmation to headset: {}", e)
                    }
                };
                data = &buffer[..size.0];
                break;
            }
            Err(ref e) if e.kind() == WouldBlock => {
                error!(
                    "Waiting for response from headset timed out, re-sending start packet and trying again."
                );
                match socket
                    .send_to(
                        &[0x01],
                        format!("{}:{}", config.headset_ip, config.headset_port),
                    )
                    .await
                {
                    Ok(_) => {}
                    Err(e) => {
                        error!("Failed to send start byte to headset: {}", e)
                    }
                };
            }

            Err(e) => {
                error!("There was a problem receiving data from the socket: {}", e);
            }
        };
    }
    data.to_vec()
}

pub async fn handle_client_write_csv(config: McscConfig, csv_path: PathBuf) {
    info!(
        "Firing packets at {}:{}",
        config.headset_ip, config.headset_port
    );

    let socket = match UdpSocket::bind(format!("0.0.0.0:{}", config.headset_port)).await {
        Ok(socket) => socket,
        Err(e) => {
            panic!("Failed to bind to 0.0.0.0:{}! {}", config.headset_port, e)
        }
    };

    if csv_path.exists() {
        warn!(
            "{} is an existing file, overwriting in 2 seconds!",
            csv_path.display()
        );
        thread::sleep(Duration::from_millis(2000));
    }

    let csv_file = match File::create(csv_path.clone()) {
        Ok(csv_file) => csv_file,
        Err(e) => {
            panic!("Could not open {} for writing: {}", csv_path.display(), e)
        }
    };

    let header = [
        "index",
        "strength",
        "attention",
        "meditation",
        "delta",
        "theta",
        "low_alpha",
        "high_alpha",
        "low_beta",
        "high_beta",
        "low_gamma",
        "high_gamma",
    ];

    let mut wtr = csv::Writer::from_writer(csv_file);

    // Write header
    wtr.write_record(header)
        .expect("Could not write to file despite being able to create it.");

    let mut index = 0;

    match socket
        .send_to(
            // Indicate that the headset should start sending us bytes
            &[0x01],
            format!("{}:{}", config.headset_ip, config.headset_port),
        )
        .await
    {
        Ok(_) => {}
        Err(e) => {
            error!("Failed to send start byte to headset: {}", e)
        }
    };

    let socket = Arc::new(Mutex::new(socket));

    loop {
        let data = get_frame(&socket, &config).await;
        match String::from_utf8(data.clone()) {
            Ok(data_decoded) => {
                if data_decoded == "FUCK" {
                    warn!("Headset reports that no EEG data is available yet.");
                } else {
                    let mut rdr = csv::ReaderBuilder::new()
                        .has_headers(false)
                        .from_reader(data.as_slice());

                    if let Some(result) = rdr.records().next() {
                        match result {
                            Ok(result) => {
                                if result.len() == header.len() - 1 {
                                    let mut new_record = StringRecord::new();
                                    new_record.push_field(&index.to_string());

                                    // Extend the new record with the original record's fields
                                    new_record.extend(result.iter());

                                    debug!("Got valid record: {}", data_decoded);
                                    wtr.write_record(&new_record).unwrap();
                                    wtr.flush().unwrap();
                                    index += 1;
                                // We already wrote the header, so we can unwrap this
                                } else {
                                    error!(
                                        "Record doesn't have same field count as header: {}",
                                        data_decoded
                                    )
                                }
                            }
                            Err(e) => {
                                error!("Got invalid record from string {}:{}", data_decoded, e)
                            }
                        };
                    } else {
                        error!("Got invalid record from string {}", data_decoded);
                    }
                    info!("Received from headset: {}", data_decoded);
                    info!("Sample is number {index}");
                }
            }
            Err(e) => {
                error!("{e}");
            }
        };
    }
}

pub async fn use_model(
    config: &McscConfig,
    data_frame: Option<&Vec<u8>>,
) -> Result<((i64, i64), (i64, i64))> {
    // i have no fucking idea how this works

    let mut model = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .commit_from_file(&config.onnx_path)?;

    info!(
        "Firing packets at {}:{}",
        &config.headset_ip, &config.headset_port
    );

    let input_data_bytes = if data_frame.is_none() {
        let socket = match UdpSocket::bind(format!("0.0.0.0:{}", &config.headset_port)).await {
            Ok(socket) => socket,
            Err(e) => {
                panic!("Failed to bind to 0.0.0.0:{}! {}", &config.headset_port, e)
            }
        };

        match &socket
            .send_to(
                &[0x01],
                format!("{}:{}", &config.headset_ip, &config.headset_port),
            )
            .await
        {
            Ok(_) => {}
            Err(e) => {
                error!("Failed to send start byte to headset: {}", e)
            }
        };

        &get_frame(&Arc::new(Mutex::new(socket)), config).await
    } else {
        data_frame.unwrap()
    };

    let s = std::str::from_utf8(input_data_bytes).expect("Invalid UTF-8");

    // Split, parse, and collect the last 8 values
    let input_data = s
        .split(',')
        .map(|v| v.trim().parse::<i64>().expect("Invalid number"))
        .collect::<Vec<i64>>()
        .into_iter()
        .rev()
        .take(8)
        .collect::<Vec<i64>>()
        .into_iter()
        .rev()
        .collect();

    // Convert Vec<u8> to ndarray::Array
    let input_array = Array::from_shape_vec((1, 8), input_data)?;

    // Create an ort::Value from the array
    let input_tensor = Value::from_array(input_array)?;

    // Run inference
    let outputs = model.run(ort::inputs![input_tensor])?;

    // Extract prediction
    let probability = outputs["output_probability"].try_extract_map::<i64, f32>()?;

    if probability.is_empty() {
        panic!("Model returned no data.");
    }

    let (top_class, top_confidence) = probability
        .iter()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(class, prob)| (*class, *prob * 100.0))
        .expect("Failed to find max prediction");

    let (bottom_class, bottom_confidence) = probability
        .iter()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(class, prob)| (*class, *prob * 100.0))
        .expect("Failed to find min prediction");

    info!(
        "Prediction results:\n  Top    -> class {} ({:.2}%)\n  Bottom -> class {} ({:.2}%)",
        top_class, top_confidence, bottom_class, bottom_confidence
    );

    Ok((
        (top_class, top_confidence.round() as i64),
        (bottom_class, bottom_confidence.round() as i64),
    ))
}
