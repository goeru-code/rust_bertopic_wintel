use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

use eframe::egui;
use pyo3::prelude::*;
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread;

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

// Topic, record ID, resolution word count.
type TopicMinimum = (i64, String, usize);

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

fn output_wrapped_cell(ui: &mut egui::Ui, width: f32, value: &str, is_header: bool) {
    ui.vertical(|ui| {
        ui.set_width(width);

        let rich_text = if is_header {
            egui::RichText::new(value)
                .monospace()
                .strong()
                .color(ZINC_100)
        } else {
            egui::RichText::new(value).monospace().color(ZINC_100)
        };

        ui.add(egui::Label::new(rich_text).wrap(true));
    });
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
    Success(String, Vec<TopicMinimum>, bool),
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
    topic_resolution_minima: Vec<TopicMinimum>,
    has_resolution_column: bool,
    input_record_count: usize,
    rx: Option<Receiver<PipelineMessage>>,
    pending_scroll_topic: Option<String>,
    pending_scroll_record_id: Option<String>,
    show_text: bool,
    show_optional_column: bool,
    text_column_width: f32,
    optional_column_width: f32,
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
            topic_resolution_minima: Vec::new(),
            has_resolution_column: false,
            input_record_count: 0,
            rx: None,
            pending_scroll_topic: None,
            pending_scroll_record_id: None,
            show_text: true,
            show_optional_column: true,
            text_column_width: 500.0,
            optional_column_width: 500.0,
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

            let parts: Vec<&str> = line.split('|').map(str::trim).collect();

            if parts.len() >= 3 {
                let key = format!("topic {} share {}", parts[1], parts[2]);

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

        let requested_path = self.output_file.trim();
        if requested_path.is_empty() {
            self.status_message = "Error: Output file path is empty.".to_string();
            return;
        }

        let path = PathBuf::from(requested_path);
        let output_path = if path.is_absolute() {
            path
        } else {
            match std::env::current_dir() {
                Ok(current_dir) => current_dir.join(path),
                Err(e) => {
                    self.status_message = format!("Could not resolve output path: {e}");
                    return;
                }
            }
        };

        // Display the resolved path so the output location is clear.
        self.output_file = output_path.to_string_lossy().into_owned();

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
        let n_neighbors = self.n_neighbors;
        let min_cluster_size = self.min_cluster_size;
        let min_samples = self.min_samples;
        let selection_method = self.cluster_selection_method.clone();

        thread::spawn(move || {
            let result = py_result(
                input_content,
                n_neighbors,
                min_cluster_size,
                min_samples,
                selection_method,
            );

            match result {
                Ok((out, topic_minima, has_resolution_column)) => {
                    if out.starts_with("Error:") {
                        let _ = tx.send(PipelineMessage::Error(out));
                    } else {
                        // The final file is written in check_background_jobs after
                        // the summary has been appended.
                        let _ = tx.send(PipelineMessage::Success(
                            out,
                            topic_minima,
                            has_resolution_column,
                        ));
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
                    PipelineMessage::Success(out, topic_minima, has_resolution_column) => {
                        self.output_text = out;
                        self.topic_resolution_minima = topic_minima;
                        self.has_resolution_column = has_resolution_column;

                        let summary_section = self.build_summary();
                        let final_output = format!("{}{}", self.output_text, summary_section);

                        self.output_text = final_output.clone();

                        match fs::write(&self.output_file, &final_output) {
                            Ok(()) => {
                                self.status_message = format!(
                                    "Analysis complete. Output written to {}",
                                    self.output_file
                                );
                            }
                            Err(e) => {
                                self.status_message = format!(
                                    "Analysis completed, but could not write {}: {}",
                                    self.output_file, e
                                );
                            }
                        }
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

fn py_result(
    input_content: String,
    n_neighbors: usize,
    min_cluster_size: usize,
    min_samples: usize,
    selection_method: String,
) -> PyResult<(String, Vec<TopicMinimum>, bool)> {
    Python::with_gil(|py| {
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

def parse_records(raw_text):
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    records = []
    has_resolution_column = False

    for line in lines:
        # Expected format: record ID, quoted description, resolution text.
        match = re.match(r'^\s*(\S+)\s+"(.*?)"(?:\s+(.+?))?\s*$', line)

        if match:
            rec_id = match.group(1).strip()
            text_val = match.group(2).strip()
            has_resolution_column |= match.group(3) is not None
            resolution_val = (match.group(3) or "").strip()
        else:
            parts = re.split(r'\t+|\s+', line, maxsplit=1)

            if len(parts) == 2:
                rec_id = parts[0].strip()
                text_val = parts[1].strip().strip('"')
            else:
                rec_id = "UNKNOWN"
                text_val = line.strip().strip('"')

            resolution_val = ""

        records.append({
            "record_id": rec_id,
            "text": text_val,
            "resolution": resolution_val
        })

    return records, has_resolution_column

def execute(raw_text, n_neighbors, min_cluster_size, min_samples, method):
    records, has_resolution_column = parse_records(raw_text)

    if not records:
        return "Error: Input text contains no valid lines.", [], False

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

    # Topics are calculated from descriptions; resolutions are metadata.
    clean_texts = df["text"].tolist()
    topics, probs = topic_model.fit_transform(clean_texts)
    df["topic"] = topics

    # Count Unicode letter/number sequences; punctuation is ignored.
    def count_words(value):
        return len(re.findall(r"[^\W_]+", str(value), flags=re.UNICODE))

    df["resolution_word_count"] = df["resolution"].map(count_words)

    # Keep the first record when multiple records tie for the minimum.
    topic_minima = []
    for topic, topic_df in df.groupby("topic", sort=True):
        min_index = topic_df["resolution_word_count"].idxmin()
        row = df.loc[min_index]
        topic_minima.append((
            int(topic),
            str(row["record_id"]),
            int(row["resolution_word_count"])
        ))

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
        "record_id",
        "text",
        "resolution"
    ]

    export_df = ranked_df[output_columns].copy()

    export_df["text"] = export_df["text"].map(
        lambda x: x if len(x) <= 1000 else x[:997] + "..."
    )

    export_df["topic_score"] = export_df["topic_score"].map(
        lambda x: f"{x:.4f}"
    )

    def clean_field(value):
        return (
            str(value)
            .replace("\t", " ")
            .replace("\r", " ")
            .replace("\n", " ")
            .replace("|", "/")
        )

    header = (
        f"INPUT_RECORDS: {total_rows}\n\n"
        "topic_score | topic | share | record_id | text | resolution\n"
    )

    out_lines = [header]

    for _, row in export_df.iterrows():
        out_lines.append(
            f"{clean_field(row['topic_score'])} | "
            f"{clean_field(row['topic'])} | "
            f"{clean_field(row['share'])} | "
            f"{clean_field(row['record_id'])} | "
            f"{clean_field(row['text'])} | "
            f"{clean_field(row['resolution'])}\n"
        )

    return "".join(out_lines), topic_minima, has_resolution_column
"#;

        let module = PyModule::from_code(py, code, c"pipeline.py", c"pipeline")?;
        let func = module.getattr("execute")?;

        let result: (String, Vec<TopicMinimum>, bool) = func
            .call1((
                input_content,
                n_neighbors,
                min_cluster_size,
                min_samples,
                selection_method,
            ))?
            .extract()?;

        Ok(result)
    })
}

impl eframe::App for BerTopicApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.check_background_jobs();

        // Bottom panel: summary on the left, per-topic evaluation on the right.
        egui::TopBottomPanel::bottom("summary_panel")
            .resizable(true)
            .default_height(280.0)
            .min_height(150.0)
            .max_height(450.0)
            .show(ctx, |ui| {
                let panel_size = ui.available_size();
                let divider_spacing = ui.spacing().item_spacing.x;
                let left_width = (panel_size.x * 0.64)
                    .min(panel_size.x - divider_spacing - 200.0)
                    .max(0.0);
                let panel_height = panel_size.y;

                ui.horizontal(|ui| {
                    // Left: summarized topics.
                    ui.allocate_ui_with_layout(
                        egui::vec2(left_width, panel_height),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            egui::Frame::group(ui.style())
                                .fill(ZINC_800)
                                .stroke(egui::Stroke::new(1.0, ZINC_700))
                                .rounding(egui::Rounding::same(6.0))
                                .inner_margin(egui::Margin::same(10.0))
                                .show(ui, |ui| {
                                    ui.set_min_size(ui.available_size());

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

                                    egui::ScrollArea::vertical()
                                        .id_source("summary_scroll_area")
                                        .auto_shrink([false, false])
                                        .show(ui, |ui| {
                                            let spacing = 8.0;
                                            let button_width = ((ui.available_width()
                                                - spacing * 4.0)
                                                / 5.0)
                                                .min(160.0)
                                                .max(80.0);

                                            ui.set_width(ui.available_width());

                                            egui::Grid::new("summary_grid")
                                                .spacing(egui::vec2(spacing, spacing))
                                                .show(ui, |ui| {
                                                    for (idx, item) in
                                                        self.summary_items.iter().enumerate()
                                                    {
                                                        let bg = if idx % 2 == 0 {
                                                            ZINC_700
                                                        } else {
                                                            ZINC_600
                                                        };

                                                        let button = egui::Button::new(
                                                            egui::RichText::new(item)
                                                                .color(ZINC_100)
                                                                .strong(),
                                                        )
                                                        .wrap(true)
                                                        .fill(bg)
                                                        .stroke(egui::Stroke::new(1.0, ZINC_400))
                                                        .rounding(egui::Rounding::same(8.0));

                                                        if ui
                                                            .add_sized(
                                                                [button_width, 40.0],
                                                                button,
                                                            )
                                                            .clicked()
                                                        {
                                                            let parts: Vec<&str> =
                                                                item.split_whitespace().collect();

                                                            if parts.len() >= 2 {
                                                                self.pending_scroll_topic =
                                                                    Some(parts[1].to_string());
                                                                ctx.request_repaint();
                                                            }
                                                        }

                                                        if (idx + 1) % 5 == 0 {
                                                            ui.end_row();
                                                        }
                                                    }
                                                });
                                        });
                                });
                        },
                    );

                    ui.separator();

                    // Right: clickable shortest-resolution results.
                    let right_width = ui.available_width();

                    ui.allocate_ui_with_layout(
                        egui::vec2(right_width, panel_height),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            egui::Frame::group(ui.style())
                                .fill(ZINC_800)
                                .stroke(egui::Stroke::new(1.0, ZINC_700))
                                .rounding(egui::Rounding::same(6.0))
                                .inner_margin(egui::Margin::same(10.0))
                                .show(ui, |ui| {
                                    ui.set_min_size(ui.available_size());

                                    let heading_color = if self.has_resolution_column {
                                        ZINC_100
                                    } else {
                                        ZINC_400
                                    };
                                    ui.label(
                                        egui::RichText::new("Shortest resolution per topic")
                                            .strong()
                                            .color(heading_color),
                                    );
                                    let explanation = if self.has_resolution_column {
                                        "Punctuation is ignored when counting words."
                                    } else {
                                        "No resolution column in the analyzed records."
                                    };
                                    ui.label(egui::RichText::new(explanation).color(ZINC_400));
                                    ui.separator();

                                    ui.add_enabled_ui(self.has_resolution_column, |ui| {
                                        egui::ScrollArea::vertical()
                                            .id_source("topic_resolution_minima")
                                            .auto_shrink([false, false])
                                            .show(ui, |ui| {
                                                for (topic, record_id, word_count) in
                                                    &self.topic_resolution_minima
                                                {
                                                    let label = format!(
                                                        "Topic {topic} — Record: {record_id} — {word_count} words"
                                                    );

                                                    if ui
                                                        .add(
                                                            egui::Button::new(label)
                                                                .wrap(true)
                                                                .fill(ZINC_700)
                                                                .stroke(egui::Stroke::new(
                                                                    1.0, ZINC_600,
                                                                )),
                                                        )
                                                        .clicked()
                                                    {
                                                        self.pending_scroll_record_id =
                                                            Some(record_id.clone());
                                                        ctx.request_repaint();
                                                    }

                                                    ui.separator();
                                                }
                                            });
                                    });
                                });
                        },
                    );
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            // Compact header with Info popup.
            egui::Frame::default()
                .fill(ZINC_900)
                .inner_margin(egui::Margin::symmetric(8.0, 4.0))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("BERTopic Rust");

                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                ui.menu_button("Info", |ui| {
                                    ui.set_min_width(800.0);

                                    egui::ScrollArea::vertical()
                                        .max_height(800.0)
                                        .show(ui, |ui| {
                                            ui.label("BERTopic Rust Tool");
                                            ui.separator();
                                            ui.label(
                                                "Data records analysis / topic building in offline mode.",
                                            );
                                            ui.label("For sensitive data, for example.");
                                            ui.add_space(8.0);

                                            ui.label(
                                                r#""#,
                                            );

                                            ui.add_space(12.0);

                                            ui.add(
                                                egui::Image::new(egui::include_image!("info.jpg"))
                                                    .fit_to_exact_size(egui::vec2(800.0, 450.0)),
                                            );
                                        });
                                });
                            },
                        );
                    });
                });

            ui.add_space(8.0);

            // Input section.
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
                            "Input Text (Paste your record IDs, quoted description, and optional resolution below; one per line)",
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
                                    .hint_text(
                                        "INC000014999999\t\"Description here...\"\toptional \"Resolution text here...\"",
                                    )
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(8),
                            );

                        });
                });

            ui.add_space(10.0);

            // Parameters.
            egui::Frame::group(ui.style())
                .fill(ZINC_800)
                .stroke(egui::Stroke::new(1.0, ZINC_700))
                .rounding(egui::Rounding::same(6.0))
                .inner_margin(egui::Margin::same(10.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        egui::RichText::new("Parameters")
                            .strong()
                            .color(ZINC_100),
                    );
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
                                        egui::Slider::new(
                                            &mut self.min_cluster_size,
                                            2..=50,
                                        ),
                                    );
                                });
                            });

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
                                            egui::RichText::new(
                                                &self.cluster_selection_method,
                                            )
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

            // Run button and status.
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

            // Pipeline output with zebra-striped rows.
            egui::Frame::group(ui.style())
                .fill(ZINC_900)
                .stroke(egui::Stroke::new(1.0, ZINC_800))
                .rounding(egui::Rounding::same(6.0))
                .inner_margin(egui::Margin::same(10.0))
                .show(ui, |ui| {
                    ui.visuals_mut().extreme_bg_color = ZINC_900;
                    ui.set_width(ui.available_width());

                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new("BERTopic Pipeline Output")
                                .strong()
                                .color(ZINC_100),
                        );

                        if ui
                            .button(if self.show_text {
                                "Collapse text"
                            } else {
                                "Expand text"
                            })
                            .clicked()
                        {
                            self.show_text = !self.show_text;
                        }

                        if ui
                            .button(if self.show_optional_column {
                                "Collapse resolution"
                            } else {
                                "Expand resolution"
                            })
                            .clicked()
                        {
                            self.show_optional_column = !self.show_optional_column;
                        }

                        ui.add(
                            egui::Slider::new(
                                &mut self.text_column_width,
                                150.0..=1200.0,
                            )
                            .text("Text width"),
                        );

                        ui.add(
                            egui::Slider::new(
                                &mut self.optional_column_width,
                                150.0..=1200.0,
                            )
                            .text("Resolution width"),
                        );
                    });

                    ui.add_space(5.0);

                    let output_height = ui.available_height();

                    egui::ScrollArea::both()
                        .id_source("output_scroll_area")
                        .auto_shrink([false, false])
                        .max_height(output_height)
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());

                            let mut result_row_index = 0usize;

                            for line in self.output_text.lines() {
                                let parts: Vec<&str> =
                                    line.split('|').map(str::trim).collect();

                                if parts.len() == 6 {
                                    let is_header = parts[0] == "topic_score";

                                    let row_fill = if is_header {
                                        ZINC_700
                                    } else {
                                        let fill = if result_row_index % 2 == 0 {
                                            ZINC_900
                                        } else {
                                            ZINC_800
                                        };
                                        result_row_index += 1;
                                        fill
                                    };

                                    let topic_id = if is_header {
                                        None
                                    } else {
                                        Some(parts[1].to_string())
                                    };

                                    let row_response = egui::Frame::default()
                                        .fill(row_fill)
                                        .inner_margin(egui::Margin::symmetric(6.0, 4.0))
                                        .show(ui, |ui| {
                                            ui.set_min_width(ui.available_width());

                                            ui.horizontal(|ui| {
                                                for value in &parts[..4] {
                                                    let text = egui::RichText::new(*value)
                                                        .monospace()
                                                        .color(ZINC_100);

                                                    let text = if is_header {
                                                        text.strong()
                                                    } else {
                                                        text
                                                    };

                                                    ui.label(text);
                                                    ui.add_space(8.0);
                                                }

                                                if self.show_text {
                                                    output_wrapped_cell(
                                                        ui,
                                                        self.text_column_width,
                                                        parts[4],
                                                        is_header,
                                                    );
                                                }

                                                if self.show_optional_column {
                                                    output_wrapped_cell(
                                                        ui,
                                                        self.optional_column_width,
                                                        parts[5],
                                                        is_header,
                                                    );
                                                }
                                            });
                                        });

                                    if let Some(topic) = topic_id {
                                        if self.pending_scroll_topic.as_deref()
                                            == Some(topic.as_str())
                                        {
                                            ui.scroll_to_rect(
                                                row_response.response.rect,
                                                Some(egui::Align::TOP),
                                            );
                                            self.pending_scroll_topic = None;
                                        }
                                    }

                                    // Record ID is the fourth output field (parts[3]).
                                    if self.pending_scroll_record_id.as_deref()
                                        == Some(parts[3])
                                    {
                                        ui.scroll_to_rect(
                                            row_response.response.rect,
                                            Some(egui::Align::TOP),
                                        );
                                        self.pending_scroll_record_id = None;
                                    }
                                } else {
                                    ui.label(
                                        egui::RichText::new(line)
                                            .monospace()
                                            .color(ZINC_100),
                                    );
                                }
                            }
                        });
                });
        });
    }
}
