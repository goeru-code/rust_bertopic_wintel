use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

use eframe::egui;
use pyo3::prelude::*;
use std::collections::HashSet;
use std::fs;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread;

// Define explicit Zinc color constants for consistent application
const ZINC_950: egui::Color32 = egui::Color32::from_rgb(9, 9, 11);
const ZINC_900: egui::Color32 = egui::Color32::from_rgb(24, 24, 27);
const ZINC_800: egui::Color32 = egui::Color32::from_rgb(39, 39, 42);
const ZINC_700: egui::Color32 = egui::Color32::from_rgb(63, 63, 70);
const ZINC_600: egui::Color32 = egui::Color32::from_rgb(82, 82, 91);
const ZINC_400: egui::Color32 = egui::Color32::from_rgb(161, 161, 170);
const ZINC_100: egui::Color32 = egui::Color32::from_rgb(244, 244, 245);
const SKY_100: egui::Color32 = egui::Color32::from_rgb(224, 242, 254);
const SKY_250: egui::Color32 = egui::Color32::from_rgb(186, 230, 253);
const SKY_400: egui::Color32 = egui::Color32::from_rgb(56, 189, 248);
const SKY_550: egui::Color32 = egui::Color32::from_rgb(14, 165, 233);
const SKY_700: egui::Color32 = egui::Color32::from_rgb(3, 105, 161);

fn apply_dark_zinc_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();

    visuals.panel_fill = ZINC_950;
    visuals.window_fill = ZINC_950;
    visuals.faint_bg_color = ZINC_900;
    visuals.extreme_bg_color = ZINC_900;

    visuals.widgets.noninteractive.bg_fill = ZINC_900;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, ZINC_800);
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, ZINC_100);

    visuals.widgets.inactive.bg_fill = ZINC_800;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, ZINC_700);
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, ZINC_100);

    visuals.widgets.hovered.bg_fill = ZINC_700;
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, ZINC_600);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, ZINC_100);

    visuals.widgets.active.bg_fill = ZINC_600;
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, ZINC_400);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0, ZINC_100);

    visuals.selection.bg_fill = ZINC_700;
    visuals.selection.stroke = egui::Stroke::new(1.0, ZINC_100);

    ctx.set_visuals(visuals);
}

fn main() -> eframe::Result<()> {
    pyo3::prepare_freethreaded_python();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 960.0])
            .with_title("BERTopic Rust - paraphrase-multilingual-MiniLM-L12-v2"),
        ..Default::default()
    };

    eframe::run_native(
        "BERTopic Rust",
        options,
        Box::new(|cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);
            apply_dark_zinc_theme(&cc.egui_ctx);
            Box::new(BerTopicApp::default())
        }),
    )
}

enum PipelineMessage {
    Success(String),
    Error(String),
}

struct BerTopicApp {
    input_text: String,
    output_file: String,
    n_neighbors: usize,
    min_cluster_size: usize,
    min_samples: usize,
    cluster_selection_method: String,
    status_message: String,
    is_processing: bool,
    output_text: String,
    summary_items: Vec<String>,
    input_record_count: usize,
    rx: Option<Receiver<PipelineMessage>>,
    pending_scroll_topic: Option<String>,
}

impl Default for BerTopicApp {
    fn default() -> Self {
        Self {
            input_text: String::new(),
            output_file: "output.txt".to_string(),
            n_neighbors: 25,
            min_cluster_size: 15,
            min_samples: 5,
            cluster_selection_method: "eom".to_string(),
            status_message: "Ready.".to_string(),
            is_processing: false,
            output_text: String::new(),
            summary_items: Vec::new(),
            input_record_count: 0,
            rx: None,

            pending_scroll_topic: None,
        }
    }
}

impl BerTopicApp {
    fn build_summary(&mut self) -> String {
        let mut seen = HashSet::new();
        let mut summary_lines = Vec::new();

        for line in self.output_text.lines() {
            if line.starts_with("INPUT_RECORDS:")
                || line.starts_with("topic_score")
                || line.trim().is_empty()
            {
                continue;
            }

            let parts: Vec<&str> = line.split_whitespace().collect();

            if parts.len() >= 3 {
                let topic = parts[1];
                let share = parts[2];

                let key = format!("topic {} share {}", topic, share);

                if seen.insert(key.clone()) {
                    summary_lines.push(key);
                }
            }
        }

        self.summary_items = summary_lines.clone();

        let mut out = String::new();

        out.push_str("\n\n================================================\n");
        out.push_str(&format!(
            "Summarized Analysis ({} input records)\n",
            self.input_record_count
        ));
        out.push_str("================================================\n");

        for item in &summary_lines {
            out.push_str(item);
            out.push('\n');
        }

        out
    }

    fn run_pipeline(&mut self, ctx: egui::Context) {
        if self.input_text.trim().is_empty() {
            self.status_message = "Error: Input text area is empty.".to_string();
            return;
        }

        self.input_record_count = self
            .input_text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .count();

        self.status_message = "Processing topics... Please wait.".to_string();
        self.is_processing = true;

        let (tx, rx): (Sender<PipelineMessage>, Receiver<PipelineMessage>) = channel();
        self.rx = Some(rx);

        let input_content = self.input_text.clone();
        let output_file_path = self.output_file.clone();
        let n_neighbors = self.n_neighbors;
        let min_cluster_size = self.min_cluster_size;
        let min_samples = self.min_samples;
        let selection_method = self.cluster_selection_method.clone();

        thread::spawn(move || {
            let result = Python::with_gil(|py| -> PyResult<String> {
                let sys = py.import("sys")?;
                let path = sys.getattr("path")?;

                path.call_method1(
                    "append",
                    ("C:\\Users\\taaergo1\\AppData\\Local\\Programs\\Python\\Python314",),
                )?;

                let os = py.import("os")?;

                os.getattr("environ")?.set_item("HF_HUB_OFFLINE", "1")?;
                os.getattr("environ")?
                    .set_item("TRANSFORMERS_OFFLINE", "1")?;

                let code = cr#"
import pandas as pd
import re
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from umap import UMAP

def execute(raw_text, n_neighbors, min_cluster_size, min_samples, method):
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    if not lines:
        return "Error: Input text contains no valid lines."

    records = []

    for line in lines:
        parts = re.split(r'\t+|\s+', line, maxsplit=1)

        if len(parts) == 2:
            rec_id = parts[0].strip()
            text_val = parts[1].strip().strip('"')
        else:
            rec_id = "UNKNOWN"
            text_val = line.strip().strip('"')

        records.append({
            "record_id": rec_id,
            "text": text_val
        })

    df = pd.DataFrame(records)

    MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

    embedding_model = SentenceTransformer(MODEL_NAME)

    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )

    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method=method,
        prediction_data=True,
        core_dist_n_jobs=-1,
    )

    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        calculate_probabilities=True,
        verbose=False,
    )

    clean_texts = df["text"].tolist()

    topics, probs = topic_model.fit_transform(clean_texts)

    df["topic"] = topics

    if probs is not None:
        df["topic_score"] = (
            probs.max(axis=1) if len(probs.shape) > 1 else probs
        )
    else:
        df["topic_score"] = 0.0

    topic_counts = df["topic"].value_counts()
    total_rows = len(df)

    topic_share_map = {
        topic: f"{(count / total_rows) * 100:.1f}%"
        for topic, count in topic_counts.items()
    }

    df["share"] = df["topic"].map(topic_share_map)

    ranked_df = df.sort_values(
        by=["topic", "topic_score"],
        ascending=[True, False]
    )

    output_columns = [
        "topic_score",
        "topic",
        "share",
        "text",
        "record_id"
    ]

    export_df = ranked_df[output_columns].copy()

    export_df["text"] = export_df["text"].map(
        lambda x: x if len(x) <= 200 else x[:197] + "..."
    )

    export_df["topic_score"] = export_df["topic_score"].map(
        lambda x: f"{x:.4f}"
    )

    score_width = max(
        export_df["topic_score"].str.len().max(),
        len("topic_score")
    )

    topic_width = max(
        export_df["topic"].astype(str).str.len().max(),
        len("topic")
    )

    share_width = max(
        export_df["share"].astype(str).str.len().max(),
        len("share")
    )

    text_width = max(
        export_df["text"].str.len().max(),
        len("text")
    )

    rec_width = max(
        export_df["record_id"].astype(str).str.len().max(),
        len("record_id")
    )

    export_df["topic_score"] = export_df["topic_score"].str.ljust(score_width)

    export_df["topic"] = export_df["topic"].astype(str).str.ljust(topic_width)

    export_df["share"] = export_df["share"].astype(str).str.ljust(share_width)

    export_df["text"] = export_df["text"].str.ljust(text_width)

    export_df["record_id"] = export_df["record_id"].astype(str).str.ljust(rec_width)

    header = (
        f"INPUT_RECORDS: {total_rows}\n\n"
        f"{'topic_score'.ljust(score_width)}  "
        f"{'topic'.ljust(topic_width)}  "
        f"{'share'.ljust(share_width)}  "
        f"{'text'.ljust(text_width)}  "
        f"{'record_id'.ljust(rec_width)}\n"
    )

    out_lines = [header]

    for _, row in export_df.iterrows():
        out_lines.append(
            f"{row['topic_score']}  "
            f"{row['topic']}  "
            f"{row['share']}  "
            f"{row['text']}  "
            f"{row['record_id']}\n"
        )

    return "".join(out_lines)
"#;

                let module = PyModule::from_code(py, code, c"pipeline.py", c"pipeline")?;

                let func = module.getattr("execute")?;

                let res: String = func
                    .call1((
                        input_content,
                        n_neighbors,
                        min_cluster_size,
                        min_samples,
                        selection_method,
                    ))?
                    .extract()?;

                Ok(res)
            });

            match result {
                Ok(out) => {
                    if out.starts_with("Error:") {
                        let _ = tx.send(PipelineMessage::Error(out));
                    } else if let Err(e) = fs::write(&output_file_path, &out) {
                        let _ = tx.send(PipelineMessage::Error(format!(
                            "Execution finished, but failed to write output file: {}",
                            e
                        )));
                    } else {
                        let _ = tx.send(PipelineMessage::Success(out));
                    }
                }
                Err(e) => {
                    let _ = tx.send(PipelineMessage::Error(format!("Execution Error: {}", e)));
                }
            }

            ctx.request_repaint();
        });
    }

    fn check_background_jobs(&mut self) {
        if let Some(rx) = &self.rx {
            if let Ok(msg) = rx.try_recv() {
                match msg {
                    PipelineMessage::Success(out) => {
                        self.output_text = out;

                        let summary_section = self.build_summary();

                        let final_output = format!("{}{}", self.output_text, summary_section);

                        self.output_text = final_output.clone();

                        let _ = fs::write(&self.output_file, &final_output);

                        self.status_message =
                            format!("Analysis complete. Output written to {}", self.output_file);
                    }

                    PipelineMessage::Error(err_msg) => {
                        self.status_message = err_msg;
                    }
                }

                self.is_processing = false;
                self.rx = None;
            }
        }
    }
}

impl eframe::App for BerTopicApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.check_background_jobs();

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.add_space(8.0);

            egui::Frame::group(ui.style())
                .fill(ZINC_700)
                .stroke(egui::Stroke::new(1.0, ZINC_600))
                .rounding(egui::Rounding::same(6.0))
                .inner_margin(egui::Margin::same(10.0))
                .show(ui, |ui| {
                    ui.visuals_mut().extreme_bg_color = ZINC_700;

                    ui.set_width(ui.available_width());

                    ui.label(
                        egui::RichText::new(
                            "Input Text (Paste your record IDs & quotes below, one per line)",
                        )
                        .strong()
                        .color(ZINC_100),
                    );

                    ui.add_space(5.0);

                    egui::ScrollArea::vertical()
                        .id_source("input_scroll_area")
                        .max_height(100.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut self.input_text)
                                    .hint_text("INC000014999999\t\"Your description here...\"")
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(8),
                            );
                        });
                });

            ui.add_space(10.0);

            ui.add_space(10.0);

            egui::Frame::group(ui.style())
                .fill(ZINC_800)
                .stroke(egui::Stroke::new(1.0, ZINC_700))
                .rounding(egui::Rounding::same(6.0))
                .inner_margin(egui::Margin::same(10.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());

                    ui.label(egui::RichText::new("Parameters").strong().color(ZINC_100));

                    ui.add_space(5.0);

                    ui.spacing_mut().slider_width = 180.0;

                    ui.horizontal_wrapped(|ui| {
                        egui::Frame::group(ui.style())
                            .fill(SKY_100)
                            .rounding(egui::Rounding::same(6.0))
                            .inner_margin(egui::Margin::same(8.0))
                            .show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new("Output File")
                                            .size(18.0)
                                            .color(ZINC_950),
                                    );

                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.output_file)
                                            .desired_width(220.0),
                                    );
                                });
                            });

                        ui.add_space(10.0);

                        egui::Frame::group(ui.style())
                            .fill(SKY_250)
                            .rounding(egui::Rounding::same(6.0))
                            .inner_margin(egui::Margin::same(8.0))
                            .show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new("n_neighbors")
                                            .size(18.0)
                                            .color(ZINC_950),
                                    );

                                    ui.add_sized(
                                        [220.0, 0.0],
                                        egui::Slider::new(&mut self.n_neighbors, 2..=100),
                                    );
                                });
                            });

                        ui.add_space(10.0);

                        egui::Frame::group(ui.style())
                            .fill(SKY_400)
                            .rounding(egui::Rounding::same(6.0))
                            .inner_margin(egui::Margin::same(8.0))
                            .show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new("min_cluster_size")
                                            .size(18.0)
                                            .color(ZINC_100),
                                    );

                                    ui.add_sized(
                                        [220.0, 0.0],
                                        egui::Slider::new(&mut self.min_cluster_size, 2..=50),
                                    );
                                });
                            });

                        ui.add_space(10.0);

                        egui::Frame::group(ui.style())
                            .fill(SKY_550)
                            .rounding(egui::Rounding::same(6.0))
                            .inner_margin(egui::Margin::same(8.0))
                            .show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new("min_samples")
                                            .size(18.0)
                                            .color(ZINC_100),
                                    );

                                    ui.add_sized(
                                        [220.0, 0.0],
                                        egui::Slider::new(&mut self.min_samples, 1..=30),
                                    );
                                });
                            });

                        ui.add_space(10.0);

                        egui::Frame::group(ui.style())
                            .fill(SKY_700)
                            .rounding(egui::Rounding::same(6.0))
                            .inner_margin(egui::Margin::same(8.0))
                            .show(ui, |ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        egui::RichText::new("Selection Method")
                                            .size(18.0)
                                            .color(ZINC_100),
                                    );

                                    egui::ComboBox::from_id_source("method_combo")
                                        .width(140.0)
                                        .selected_text(
                                            egui::RichText::new(&self.cluster_selection_method)
                                                .size(18.0)
                                                .color(ZINC_100),
                                        )
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(
                                                &mut self.cluster_selection_method,
                                                "eom".to_string(),
                                                egui::RichText::new("eom").size(18.0),
                                            );

                                            ui.selectable_value(
                                                &mut self.cluster_selection_method,
                                                "leaf".to_string(),
                                                egui::RichText::new("leaf").size(18.0),
                                            );
                                        });
                                });
                            });
                    });
                });

            ui.add_space(10.0);

            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !self.is_processing,
                        egui::Button::new("Run BERTopic Pipeline"),
                    )
                    .clicked()
                {
                    self.run_pipeline(ctx.clone());
                }

                ui.label(&self.status_message);
            });

            ui.add_space(10.0);

            ui.add_space(10.0);

            egui::Frame::group(ui.style())
                .fill(ZINC_900)
                .stroke(egui::Stroke::new(1.0, ZINC_800))
                .rounding(egui::Rounding::same(6.0))
                .inner_margin(egui::Margin::same(10.0))
                .show(ui, |ui| {
                    ui.visuals_mut().extreme_bg_color = ZINC_900;

                    ui.set_width(ui.available_width());

                    ui.label(
                        egui::RichText::new("BERTopic Pipeline Output")
                            .strong()
                            .color(ZINC_100),
                    );

                    ui.add_space(5.0);

                    egui::ScrollArea::both()
                        .id_source("output_scroll_area")
                        .max_height(430.0)
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());

                            //let pending_topic = self.pending_scroll_topic.clone();

                            for line in self.output_text.lines() {
                                let mut topic_id: Option<String> = None;

                                let parts: Vec<&str> = line.split_whitespace().collect();

                                if parts.len() >= 3
                                    && parts[0] != "topic_score"
                                    && !line.starts_with("INPUT_RECORDS:")
                                {
                                    topic_id = Some(parts[1].to_string());
                                }

                                if let Some(topic) = &topic_id {
                                    let id = ui.make_persistent_id(format!("topic_{topic}"));

                                    let response = ui.push_id(id, |ui| {
                                        ui.label(
                                            egui::RichText::new(line).monospace().color(ZINC_100),
                                        );
                                    });

                                    if let Some(target) = &self.pending_scroll_topic {
                                        if target == topic {
                                            ui.scroll_to_rect(
                                                response.response.rect,
                                                Some(egui::Align::TOP),
                                            );

                                            self.pending_scroll_topic = None;
                                        }
                                    }
                                } else {
                                    ui.label(egui::RichText::new(line).monospace().color(ZINC_100));
                                }
                            }
                        });
                });
            ui.add_space(10.0);
            egui::Frame::group(ui.style())
                .fill(ZINC_800)
                .stroke(egui::Stroke::new(1.0, ZINC_700))
                .rounding(egui::Rounding::same(6.0))
                .inner_margin(egui::Margin::same(10.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Summarized Analysis")
                                .strong()
                                .color(ZINC_100),
                        );

                        ui.label(
                            egui::RichText::new(format!(
                                "({} input records)",
                                self.input_record_count
                            ))
                            .color(ZINC_400),
                        );
                    });

                    ui.add_space(8.0);

                    let chip_width = 160.0;
                    let columns = 10;

                    egui::ScrollArea::vertical()
                        .id_source("summary_scroll_area")
                        .max_height(230.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());

                            egui::Grid::new("summary_grid")
                                .spacing(egui::vec2(8.0, 8.0))
                                .show(ui, |ui| {
                                    for (idx, item) in self.summary_items.iter().enumerate() {
                                        let bg = if idx % 2 == 0 { ZINC_700 } else { ZINC_600 };

                                        let button = egui::Button::new(
                                            egui::RichText::new(item).color(ZINC_100).strong(),
                                        )
                                        .wrap(true)
                                        .fill(bg)
                                        .stroke(egui::Stroke::new(1.0, ZINC_400))
                                        .rounding(egui::Rounding::same(8.0));

                                        if ui.add_sized([chip_width, 40.0], button).clicked() {
                                            let parts: Vec<&str> =
                                                item.split_whitespace().collect();

                                            if parts.len() >= 2 {
                                                self.pending_scroll_topic =
                                                    Some(parts[1].to_string());

                                                ctx.request_repaint();
                                            }
                                        }

                                        if (idx + 1) % columns == 0 {
                                            ui.end_row();
                                        }
                                    }
                                });
                        });
                });
        });
    }
}
