use std::{
    env,
    fs::File,
    io::Read,
    net::Ipv4Addr,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};

// this code is kinda silly(shit) at the moment :3
// also ignore the shock collar stuff idk what this is all going to do eventually
use env_logger::Builder;
use gumdrop::Options;
use log::{LevelFilter, error, info};
use rocket::{fs::FileServer, routes};
use rzap_ng::{api_builder::OpenShockAPIBuilder, data_type::ControlType};
use serde::{Deserialize, Serialize};

pub mod headset;
pub mod server_routes;

#[derive(Deserialize, Debug, Clone)]
pub struct McscConfig {
    headset_port: i32,
    headset_ip: Ipv4Addr,
    shocker_id: String,
    onnx_path: String,
    generate_fake_data: bool,
}

#[derive(Clone)]
pub struct Manager {
    socket: Arc<Mutex<UdpSocket>>,
    config: McscConfig,
    frame_index: Arc<Mutex<i64>>,
}

#[derive(Debug, Options)]
struct MyOptions {
    #[options(help = "print help message")]
    help: bool,
    #[options(help = "be verbose")]
    verbose: bool,
    #[options(help = "specify a specific mcsc config file for mcsc-rs")]
    mcsc_config: String,

    #[options(command)]
    command: Option<Command>,
}

#[derive(Debug, Options)]
enum Command {
    // Command names are generated from variant names.
    // By default, a CamelCase name will be converted into a lowercase,
    // hyphen-separated name; e.g. `FooBar` becomes `foo-bar`.
    //
    // Names can be explicitly specified using `#[options(name = "...")]`
    #[options(help = "wait for headset connections and start recording EEG values to a csv file")]
    RecordCsv(RecordcsvOptions),

    #[options(help = "load ONNX model and start predicting")]
    Predict(PredictOptions),

    #[options(help = "start webserver")]
    Serve(ServeOptions),

    #[options(help = "test collar")]
    TestCollar(TestCollarOptions),
}

#[derive(Debug, Options)]
struct RecordcsvOptions {
    #[options(help = "csv file to write to")]
    csv_file: PathBuf,
}

#[derive(Debug, Options)]
struct PredictOptions {}

#[derive(Debug, Options)]
struct ServeOptions {}

#[derive(Debug, Default)]
enum PayloadType {
    Shock,
    #[default]
    Stop,
    Vibrate,
    Beep,
}

impl FromStr for PayloadType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "shock" => Ok(Self::Shock),
            "stop" => Ok(Self::Stop),
            "vibrate" => Ok(Self::Vibrate),
            "beep" => Ok(Self::Beep),
            _ => Err(format!("unknown payload type: {}", s)),
        }
    }
}

#[derive(Debug, Options)]
struct TestCollarOptions {
    #[options(help = "payload type (shock, stop, vibrate, beep(i think))")]
    payload_type: PayloadType,

    #[options(help = "intensity (how much hurt)")]
    intensity: u8,

    #[options(help = "duration (how long hurt) (ms)")]
    duration: u16,
}

#[derive(Serialize)]
pub struct DataFrame {
    index: i64,
    strength: i64,
    attention: i64,
    meditation: i64,
    delta: i64,
    theta: i64,
    low_alpha: i64,
    high_alpha: i64,
    low_beta: i64,
    high_beta: i64,
    low_gamma: i64,
    high_gamma: i64,
    predict_1: Option<i64>, // Possible categories for prediction data. There's probably a better way to do this, but with just 4 possible categories for now, this should be fine
    predict_2: Option<i64>,
    predict_3: Option<i64>,
    predict_4: Option<i64>,
}

use dotenv::dotenv;
use tokio::{net::UdpSocket, sync::Mutex};

use crate::server_routes::{current_model, graph, graph_predict, index, predict_data, raw_data};

#[tokio::main]
async fn main() {
    let opts = MyOptions::parse_args_default_or_exit();
    let mut config_path = std::path::Path::new("woaw.toml");

    let level = if opts.verbose {
        LevelFilter::Debug
    } else {
        LevelFilter::Info
    };

    Builder::new().filter_level(level).init();

    info!("starting");

    if !opts.mcsc_config.is_empty() {
        info!("Using McscConfig {}", opts.mcsc_config);
        config_path = Path::new(&opts.mcsc_config);
    }

    if !config_path.exists() {
        panic!(
            "Could not find boogaloo.toml! Please create one according to the documentation in the current directory."
        );
    }
    let mut config_file = File::open(config_path).expect("Could not open mcsc-rs config file.");
    let mut config_file_contents = String::new();

    config_file
        .read_to_string(&mut config_file_contents)
        .expect(
        "The McscConfig file contains non UTF-8 characters, what in the world did you put in it??",
    );

    let config_holder: McscConfig = toml::from_str(&config_file_contents)
        .expect("The McscConfig file was not formatted properly and could not be read.");

    if let Some(Command::RecordCsv(ref restore_options)) = opts.command {
        info!("Writing to {}", restore_options.csv_file.display());

        headset::handle_client_write_csv(config_holder, restore_options.csv_file.clone()).await;
    } else if let Some(Command::Predict(ref _predict_options)) = opts.command {
        info!("Starting data prediction!");

        headset::use_model(&config_holder, None).await.unwrap();
    } else if let Some(Command::Serve(ref _serve_options)) = opts.command {
        info!("Starting webserver!");

        info!(
            "Firing packets at {}:{}",
            &config_holder.headset_ip, &config_holder.headset_port
        );

        let mcsc_manager = Manager {
            socket: match UdpSocket::bind(format!("0.0.0.0:{}", &config_holder.headset_port)).await
            {
                Ok(socket) => Arc::new(Mutex::new(socket)),
                Err(e) => {
                    panic!(
                        "Failed to bind to 0.0.0.0:{}! {}",
                        &config_holder.headset_port, e
                    )
                }
            },
            config: config_holder.clone(),
            frame_index: Arc::new(Mutex::new(0)),
        };

        match mcsc_manager
            .socket
            .lock()
            .await
            .send_to(
                &[0x01],
                format!(
                    "{}:{}",
                    &config_holder.headset_ip, &config_holder.headset_port
                ),
            )
            .await
        {
            Ok(_) => {}
            Err(e) => {
                error!("Failed to send start byte to headset: {}", e)
            }
        };

        let rocket = rocket::build()
            .mount(
                "/",
                routes![
                    index,
                    graph,
                    raw_data,
                    predict_data,
                    graph_predict,
                    current_model,
                ],
            )
            .mount("/static", FileServer::from("./static"))
            .manage(mcsc_manager);

        rocket.launch().await.unwrap();
    } else if let Some(Command::TestCollar(ref collar_options)) = opts.command {
        dotenv().ok();
        let openshock_token = dotenv::var("OPENSHOCK_TOKEN").expect("missing OPENSHOCK_TOKEN");

        let app_name = env!("CARGO_PKG_NAME");
        let app_version = env!("CARGO_PKG_VERSION");

        assert_ne!(openshock_token, "");

        let openshock_api = OpenShockAPIBuilder::new()
            .with_app(app_name.to_string(), Some(app_version.to_string()))
            .with_default_api_token(openshock_token.clone())
            .build()
            .unwrap();

        info!("get shocked loser");
        openshock_api
            .post_control(
                config_holder.shocker_id,
                match collar_options.payload_type {
                    PayloadType::Stop => ControlType::Stop,
                    PayloadType::Beep => ControlType::Sound,
                    PayloadType::Shock => ControlType::Shock,
                    PayloadType::Vibrate => ControlType::Vibrate,
                },
                collar_options.intensity,
                collar_options.duration,
                Some(openshock_token),
            )
            .await
            .unwrap();
    } else {
        error!("No valid options passed!");
    }
}
