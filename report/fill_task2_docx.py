"""Insert the seven-section Task 2 report into the supplied Word template."""

from pathlib import Path
import re
import struct
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import xml.etree.ElementTree as ET


ROOT = Path(__file__).parent
SOURCE = ROOT / "Final Major Assignment Report 2026 Template.docx"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Final Major Assignment Report 2026.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_R = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
q = lambda ns, name: f"{{{ns}}}{name}"
for prefix, uri in (("w", W), ("a", A), ("wp", WP), ("pic", PIC), ("r", R)):
    ET.register_namespace(prefix, uri)


def text_of(element):
    return "".join(t.text or "" for t in element.iter(q(W, "t")))


def paragraph(value, kind="body", keep_next=False, page_break=False):
    p = ET.Element(q(W, "p"))
    ppr = ET.SubElement(p, q(W, "pPr"))
    spacing = ET.SubElement(ppr, q(W, "spacing"))
    spacing.set(q(W, "after"), "100" if kind == "body" else "150")
    spacing.set(q(W, "line"), "276")
    if keep_next:
        ET.SubElement(ppr, q(W, "keepNext"))
    if page_break:
        ET.SubElement(ppr, q(W, "pageBreakBefore"))
    run = ET.SubElement(p, q(W, "r"))
    rpr = ET.SubElement(run, q(W, "rPr"))
    if kind != "body":
        ET.SubElement(rpr, q(W, "b"))
    size = ET.SubElement(rpr, q(W, "sz"))
    size.set(q(W, "val"), {"h2": "26", "h3": "22", "caption": "20"}.get(kind, "22"))
    t = ET.SubElement(run, q(W, "t"))
    t.text = value
    return p


def table(rows):
    tbl = ET.Element(q(W, "tbl"))
    props = ET.SubElement(tbl, q(W, "tblPr"))
    borders = ET.SubElement(props, q(W, "tblBorders"))
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        edge = ET.SubElement(borders, q(W, side))
        edge.set(q(W, "val"), "single")
        edge.set(q(W, "color"), "D9D9D9")
        edge.set(q(W, "sz"), "4")
    grid = ET.SubElement(tbl, q(W, "tblGrid"))
    for _ in rows[0]:
        column = ET.SubElement(grid, q(W, "gridCol"))
        column.set(q(W, "w"), str(9000 // len(rows[0])))
    for index, row in enumerate(rows):
        tr = ET.SubElement(tbl, q(W, "tr"))
        trpr = ET.SubElement(tr, q(W, "trPr"))
        ET.SubElement(trpr, q(W, "cantSplit"))
        if index == 0:
            ET.SubElement(trpr, q(W, "tblHeader"))
        for value in row:
            tc = ET.SubElement(tr, q(W, "tc"))
            if index == 0:
                tcpr = ET.SubElement(tc, q(W, "tcPr"))
                shade = ET.SubElement(tcpr, q(W, "shd"))
                shade.set(q(W, "fill"), "E8EEF4")
            cell_p = ET.SubElement(tc, q(W, "p"))
            run = ET.SubElement(cell_p, q(W, "r"))
            if index == 0:
                ET.SubElement(ET.SubElement(run, q(W, "rPr")), q(W, "b"))
            ET.SubElement(run, q(W, "t")).text = str(value)
    return tbl


def image_paragraph(path, relationship_id, image_id):
    png = path.read_bytes()
    width, height = struct.unpack(">II", png[16:24])
    cx = int(5.7 * 914400)
    cy = int(cx * height / width)
    p = ET.Element(q(W, "p"))
    drawing = ET.SubElement(ET.SubElement(p, q(W, "r")), q(W, "drawing"))
    inline = ET.SubElement(drawing, q(WP, "inline"))
    for side in ("distT", "distB", "distL", "distR"):
        inline.set(side, "0")
    extent = ET.SubElement(inline, q(WP, "extent"))
    extent.set("cx", str(cx))
    extent.set("cy", str(cy))
    docpr = ET.SubElement(inline, q(WP, "docPr"))
    docpr.set("id", str(image_id))
    docpr.set("name", path.stem)
    graphic = ET.SubElement(inline, q(A, "graphic"))
    graphic_data = ET.SubElement(graphic, q(A, "graphicData"))
    graphic_data.set("uri", PIC)
    picture = ET.SubElement(graphic_data, q(PIC, "pic"))
    nv = ET.SubElement(picture, q(PIC, "nvPicPr"))
    c_nv = ET.SubElement(nv, q(PIC, "cNvPr"))
    c_nv.set("id", "0")
    c_nv.set("name", path.name)
    ET.SubElement(nv, q(PIC, "cNvPicPr"))
    fill = ET.SubElement(picture, q(PIC, "blipFill"))
    blip = ET.SubElement(fill, q(A, "blip"))
    blip.set(q(R, "embed"), relationship_id)
    ET.SubElement(ET.SubElement(fill, q(A, "stretch")), q(A, "fillRect"))
    shape = ET.SubElement(picture, q(PIC, "spPr"))
    transform = ET.SubElement(shape, q(A, "xfrm"))
    offset = ET.SubElement(transform, q(A, "off"))
    offset.set("x", "0")
    offset.set("y", "0")
    ext = ET.SubElement(transform, q(A, "ext"))
    ext.set("cx", str(cx))
    ext.set("cy", str(cy))
    geometry = ET.SubElement(shape, q(A, "prstGeom"))
    geometry.set("prst", "rect")
    ET.SubElement(geometry, q(A, "avLst"))
    return p


TABLE_CAPTIONS = (
    "Valid forecast origins after window filtering",
    "Model and training configuration",
    "Forecast accuracy by horizon",
    "Comparison with naive baselines",
    "Three-seed context ablation",
    "Pooled test MAE for each ablation seed",
    "Context ablation at the first and fifth horizons",
)
table_number = 0


def add(nodes, heading, body):
    global table_number
    # Preserve the three top-level Task 2 headings required by the template.
    section = heading.split(".")[1].strip()
    template_heading = {
        "1": "2.1. Problem Description",
        "3": "2.2. Model Architecture and Design",
        "5": "2.3. Experimental Results",
    }.get(section)
    if template_heading:
        nodes.append(paragraph(template_heading, "h2", keep_next=True))
    subsection_start = {"1": 1, "2": 4, "3": 1, "4": 5, "5": 1, "6": 4, "7": 10}[section]
    template_section = "1" if section in ("1", "2") else "2" if section in ("3", "4") else "3"
    for offset, (title, content) in enumerate(body):
        title_text = title.split(". ", 1)[-1] if ". " in title else title
        nodes.append(paragraph(f"2.{template_section}.{subsection_start + offset}. {title_text}", "h3", keep_next=True))
        for item in content:
            if isinstance(item, ET.Element) and item.tag == q(W, "tbl"):
                table_number += 1
                nodes.append(paragraph(f"Table 2.{table_number}. {TABLE_CAPTIONS[table_number - 1]}", "caption", keep_next=True))
            nodes.append(item if isinstance(item, ET.Element) else paragraph(item))


nodes = []
add(nodes, "2.1. Problem Description", [
    ("Title", [
        "Five consecutive hourly bike rental forecasts using an LSTM encoder–decoder with Bahdanau attention.",
    ]),
    ("2.1.1. Research Objective", [
        "We forecast total bike rentals for five consecutive hours from one 24-hour history. Our model combines an LSTM [2], an encoder–decoder [3] and Bahdanau attention [4].",
    ]),
    ("2.1.2. Input and Output", [
        "Let t be the last observed hour. Input X has shape 24 × 19 and covers t−23 through t. Output contains five predictions for cnt(t+1) through cnt(t+5). The last observed count cnt(t) initializes the decoder; no future count is provided at inference.",
        "The workflow sorts and encodes the data, splits it chronologically, fits scalers on training rows, creates complete 24-to-5 windows, trains and selects a checkpoint by validation loss, then evaluates autoregressive forecasts on the test period.",
    ]),
])
add(nodes, "2.2. Dataset and Data Preprocessing", [
    ("2.2.1. Dataset Description", [
        "The UCI Bike Sharing dataset [1] can be downloaded at https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip. Its hour.csv contains 17,379 observed hourly records from 1 January 2011 to 31 December 2012. The target cnt is total rentals and equals casual + registered. The model uses historical counts, calendar fields and observed weather; future values are not inputs.",
    ]),
    ("2.2.2. Exploratory Data Analysis", [
        "The CSV has no blank cells or duplicate timestamps. It has 75 gaps covering 165 unrecorded hours. In training data, mean demand peaks at 17:00 (390.9) and is lowest at 04:00 (5.2). Mean cnt differs across train, validation and test: 159.9, 281.0 and 235.7. These findings motivate calendar features and chronological evaluation; they do not establish 24 hours as the best history length.",
        image_paragraph(ROOT.parent / "outputs/figures/eda_overview.png", "rId100", 100),
        paragraph("Figure 2.2. Rental distribution, training-period patterns and split means.", "caption"),
    ]),
    ("2.2.3. Feature Engineering", [
        "The 19 inputs are season, yr, mnth, hr, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed, hr_sin, hr_cos, mnth_sin, mnth_cos, weekday_sin, weekday_cos and historical cnt. Season and weathersit remain numeric codes rather than one-hot vectors. We exclude instant and the date string after sorting, and omit casual and registered because they sum to cnt.",
    ]),
    ("2.2.4. Data Splitting and Normalization", [
        "After chronological sorting, we split 12,165 train rows (1 January 2011 00:00 to 27 May 2012 01:00), 2,607 validation rows (27 May to 12 September 2012 16:00) and 2,607 test rows (12 September 2012 17:00 to 31 December 2012 23:00). Feature and target scalers are fitted only on training rows. Later splits may use preceding rows as historical context, while their target labels remain inside their own split.",
    ]),
    ("2.2.5. Sliding Window Construction", [
        "We use 24 observed hours to cover a full daily cycle and forecast the following five. A 29-hour window cannot start or end at every row; split boundaries and 75 timestamp gaps remove further origins. Windows crossing an unrecorded hour are discarded and no rows are interpolated.",
        table([["Split", "Valid forecast origins"], ["Train", "10,404"], ["Validation", "2,603"], ["Test", "2,469"], ["Total", "15,476"]]),
    ]),
])
add(nodes, "2.3. Model Architecture and Design", [
    ("2.3.1. Overall Model Architecture", [
        "The encoder turns 24 historical vectors into 24 hidden states. Attention summarizes them at each decoder step. The decoder predicts one count at a time and repeats this process five times.",
        image_paragraph(ROOT.parent / "outputs/figures/architecture_overview.png", "rId103", 103),
        paragraph("Figure 2.3. Simplified LSTM encoder, attention and decoder architecture.", "caption"),
    ]),
    ("2.3.2. LSTM Encoder", [
        "A two-layer LSTM with 64 hidden units per layer maps input (B, 24, 19) to encoder states (B, 24, 64). Its final hidden and cell states initialize the decoder. We chose this moderate capacity as a starting configuration, without a hyperparameter search.",
    ]),
    ("2.3.3. Bahdanau Attention Mechanism", [
        "At decoder step k, additive attention scores each encoder state h_i against the previous top-layer decoder state s_(k−1): e_(k,i) = v_a^T tanh(W_s s_(k−1) + W_h h_i). Softmax produces weights α_(k,i); context c_k is their weighted sum over the 24 encoder states. The implemented linear layers have no biases.",
    ]),
    ("2.3.4. LSTM Decoder", [
        "The decoder LSTM receives the preceding count and 64-dimensional attention context, a 65-value input. Its 64-value output, context and preceding count form a 129-value readout input. A linear 129-to-64 layer, ReLU and linear 64-to-1 layer predict the next count. In validation and test, the decoder uses its own earlier predictions after the first step.",
    ]),
])
add(nodes, "2.4. Training Strategy and Experimental Setup", [
    ("2.4.1. Training Configuration", [
        table([
            ["Setting", "Value"], ["Encoder / decoder layers", "2 / 2"], ["Hidden units; parameters", "64; 138,497"],
            ["Loss; optimizer", "Five-step MSE; AdamW"], ["Learning rate; weight decay", "0.001; 0.00001"],
            ["Batch size; dropout", "128; 0.2"], ["Gradient clip; initial forcing", "1.0; 0.5"],
            ["Max epochs; patience; seed", "35; 8; 42"],
        ]),
    ]),
    ("2.4.2. Teacher Forcing Strategy", [
        "During training, teacher forcing follows max(0, 0.5[1-(epoch-1)/35]). Validation and test use none. The main checkpoint was selected at epoch 5, when the training probability was about 0.44.",
    ]),
    ("2.4.3. Model Optimization and Checkpoint Selection", [
        "We chose AdamW as a standard neural network optimizer and minimized five-step MSE. ReduceLROnPlateau uses factor 0.5 and patience 3; early stopping uses patience 8. The lowest autoregressive validation MSE selected epoch 5 (0.1756), and training stopped at epoch 13.",
    ]),
    ("2.4.4. Training and Inference Workflow", [
        "Sort and engineer features → split and scale → construct complete windows → train and validate → restore best checkpoint → forecast test autoregressively → inverse-scale and evaluate.",
    ]),
])
add(nodes, "2.5. Evaluation Methodology", [
    ("2.5.1. Evaluation Metrics", [
        "Predictions are inverse-scaled to rentals per hour and clipped at zero. MAE = mean(|y−ŷ|); RMSE = sqrt(mean((y−ŷ)²)). Standard R² and Nash–Sutcliffe efficiency [6] both equal 1 − Σ(y−ŷ)² / Σ(y−ȳ)² on the same observation vector, so their reported values match. Squared Pearson correlation is a different measure.",
    ]),
    ("2.5.2. Multi-horizon Evaluation", [
        "Each of five horizons is scored across 2,469 test forecast origins. Macro metrics average the five horizon scores. Overall pooled metrics use all 12,345 horizon-specific predictions. Overlapping forecast windows are not independent observations for significance tests.",
    ]),
    ("2.5.3. Baseline Methods", [
        "Persistence repeats the last observed count for all five hours. Daily seasonal naive uses the count exactly 24 hours before each forecast hour. Both use all 2,469 complete test windows. Weekly seasonal naive uses the same clock hour 168 hours earlier and is defined for 2,414 windows; 55 windows lack at least one prior-week observation.",
    ]),
])
add(nodes, "2.6. Experimental Results and Discussion", [
    ("2.6.1. Forecasting Performance by Horizon", [
        table([
            ["Horizon", "R² / NSE", "MAE", "RMSE"],
            ["t+1", "0.9408", "34.1007", "52.6394"], ["t+2", "0.9152", "40.7705", "62.8955"],
            ["t+3", "0.9052", "43.3751", "66.3678"], ["t+4", "0.8947", "45.9726", "69.9566"],
            ["t+5", "0.8781", "49.4454", "75.2998"], ["Macro", "0.9068", "42.7329", "65.4318"],
            ["Overall", "0.9069", "42.7329", "65.8717"],
        ]),
    ]),
    ("2.6.2. Performance Across Forecast Horizons", [
        "Accuracy declines farther ahead: MAE rises from 34.10 at t+1 to 49.45 at t+5, while R² falls from 0.9408 to 0.8781. The decoder feeds each prior prediction into the next step, so errors can propagate.",
    ]),
    ("2.6.3. Comparison with Baseline Methods", [
        table([["Method", "MAE", "RMSE"], ["Persistence", "166.89", "234.95"],
               ["Daily seasonal naive", "79.99", "132.60"],
               ["Weekly naive (2,414)", "64.21", "108.01"],
               ["Bahdanau (same 2,414)", "43.17", "66.33"],
               ["Original Bahdanau (2,469)", "42.73", "65.87"]]),
        "The original Bahdanau checkpoint is the main submitted model. Its full-test MAE is 42.73; on the 2,414 origins where weekly naive is defined, its MAE is 43.17 versus 64.21 for weekly naive. This comparison does not isolate the attention component.",
    ]),
    ("2.6.4. Attention Ablation (24-Hour Input)", [
        "We trained zero context, fixed mean context, Bahdanau and a general-score variant with seeds 42, 43 and 44 on the same split. Values are mean ± sample standard deviation. The general-score option follows the multiplicative score form in [5], but uses a pre-step query and is not a canonical Luong decoder.",
        table([["Context", "MAE", "RMSE", "R²", "Best val MSE"],
               ["Zero", "45.52 ± 2.68", "70.60 ± 2.91", "0.8929 ± 0.0087", "0.2165 ± 0.0217"],
               ["Fixed mean", "43.48 ± 1.67", "67.85 ± 2.53", "0.9011 ± 0.0074", "0.2100 ± 0.0275"],
               ["Bahdanau", "43.99 ± 1.53", "67.56 ± 1.82", "0.9020 ± 0.0053", "0.1885 ± 0.0113"],
               ["General score", "41.74 ± 0.52", "65.22 ± 0.31", "0.9087 ± 0.0009", "0.1841 ± 0.0090"]]),
        table([["Seed", "Zero MAE", "Mean MAE", "Bahdanau MAE", "General MAE"],
               ["42", "42.7261", "42.2705", "42.7295", "41.9818"],
               ["43", "48.0595", "45.3763", "43.5359", "42.0932"],
               ["44", "45.7675", "42.7797", "45.6896", "41.1337"]]),
        table([["Context", "MAE t+1", "MAE t+5"],
               ["Zero", "35.14 ± 3.63", "52.70 ± 1.67"],
               ["Fixed mean", "33.73 ± 0.77", "50.38 ± 3.18"],
               ["Bahdanau", "34.38 ± 1.93", "50.64 ± 1.08"],
               ["General score", "33.31 ± 1.32", "47.33 ± 0.36"]]),
        "The mean MAE gap between general score and zero context grows from 1.82 at t+1 to 5.38 at t+5. This pattern is compatible with a useful context path at later horizons, but the experiment does not isolate the cause of that gap.",
        "Validation and test rankings can disagree: zero context seed 42 has best-validation MSE 0.2210, worse than Bahdanau seed 43 (0.1945), but lower test MAE (42.73 versus 43.54). Selected checkpoints across all 12 runs occur at epochs 4–10, when the 35-epoch teacher-forcing schedule still used ratios about 0.37–0.46.",
        "The main Bahdanau checkpoint's average attention weights range from 0.04058 to 0.04410, close to uniform 1/24 = 0.04167. At horizon t+1, the oldest observed hours around -23 receive slightly higher mean weight, near the same hour of the previous day. The fixed-mean control shows little measurable gain from learned Bahdanau weighting. Main Bahdanau, retrained Bahdanau seed 42 and zero context seed 42 score 42.7329, 42.7295 and 42.7261 MAE, respectively; these are distinct saved runs.",
        "All four variants have already been inspected on the test period. A future final configuration must be chosen by validation before evaluation on a fresh test period. The original Bahdanau checkpoint remains the main submitted model.",
    ]),
    ("2.6.5. Forecast Visualization", [
        "Actual and predicted counts at horizons t+1 and t+5 are shown for the first 168 valid test forecast origins. The x-axis indexes origins, which may skip clock hours after gap-crossing windows are removed.",
        image_paragraph(ROOT.parent / "outputs/figures/forecast_comparison.png", "rId101", 101),
        paragraph("Figure 2.5. Test forecasts at the first and fifth horizons.", "caption"),
        image_paragraph(ROOT.parent / "outputs/figures/attention_heatmap.png", "rId105", 105),
        paragraph("Figure 2.6. Mean attention weights from the saved main checkpoint across 2,469 test origins.", "caption"),
    ]),
    ("2.6.6. Limitations and Discussion", [
        "This study uses one city, one chronological test period, a 24-hour history and three ablation seeds. Results may shift on another period or input length. Attention does not establish a causal explanation of individual forecasts, and our experiments cannot separate autoregressive error propagation from general uncertainty. Epoch 5 was selected while teacher forcing remained about 0.44; comparing faster schedules and alternative capacities would require new training runs. We inspected all variants on the test period, so selecting a new final model requires a fresh holdout. Overlapping windows limit independence assumptions for confidence intervals.",
        "An earlier exploratory daily-data run under outputs/day/ has pooled R² 0.1668 and MAE 1,497.48 rentals/day. It has no checkpoint metadata and is not treated as a comparable result for the hourly task.",
    ]),
])
add(nodes, "2.7. Conclusion", [
    ("Conclusion", [
        "The original Bahdanau model forecasts five hours from a 24-hour history. Across 2,469 test origins, pooled MAE is 42.73, RMSE is 65.87 and R² is 0.9069, below persistence and daily seasonal naive. Bahdanau did not outperform fixed mean context across three seeds, so learned Bahdanau weighting has little measurable benefit in this setup. Separating reliance on the encoder's final state from recent counts requires further ablations. General score has the lowest mean test MAE (41.74), but this exploratory comparison is not a final model selection.",
    ]),
])


# Keep Task 2 within the template's three main sections while giving the
# problem description the five requested parts. The source blocks above are
# assembled here so the Word and Markdown outlines remain aligned.
original_nodes = list(nodes)
heading_positions = {
    text_of(node): index for index, node in enumerate(original_nodes)
    if node.tag == q(W, "p") and text_of(node).startswith("2.")
    and len(text_of(node).split(". ", 1)[0].split(".")) >= 3
}
ordered_positions = sorted({*heading_positions.values(), *(
    index for index, node in enumerate(original_nodes)
    if node.tag == q(W, "p") and text_of(node) in (
        "2.1. Problem Description", "2.2. Model Architecture and Design",
        "2.3. Experimental Results",
    )
)})


def block(title):
    start = heading_positions[title]
    next_positions = [position for position in ordered_positions if position > start]
    end = min(next_positions) if next_positions else len(original_nodes)
    return list(original_nodes[start + 1:end])


def section(title):
    return paragraph(title, "h2", keep_next=True)


def subsection(number, title, contents):
    return [paragraph(f"2.{number}. {title}", "h3", keep_next=True), *contents]


nodes = [section("2.1. Problem Description")]
nodes += subsection("1.1", "Title", block("2.1.1. Title"))
nodes += subsection("1.2", "Research Objectives", block("2.1.2. Research Objective"))
nodes += subsection("1.3", "Input", [
    paragraph("At forecast origin t, we use the preceding 24 observed hours to cover a full daily cycle. Each hour has 19 historical demand, weather and calendar values. Only observed values enter the model."),
    *block("2.1.4. Dataset Description"),
    *block("2.1.5. Exploratory Data Analysis"),
    *block("2.1.6. Feature Engineering"),
])
nodes += subsection("1.4", "Output", [
    paragraph("The output is five consecutive predictions for cnt(t+1) through cnt(t+5). The last observed cnt(t) starts the decoder; later steps use their own earlier predictions. No future count or weather is supplied."),
])
nodes += subsection("1.5", "Summary of Main Steps", [
    *block("2.1.7. Data Splitting and Normalization"),
    *block("2.1.8. Sliding Window Construction"),
    paragraph("We train the model, select its checkpoint by autoregressive validation error, inverse-scale its five test forecasts and calculate the horizon-specific metrics."),
])
for heading, number, title in (
    ("2.2.1. Overall Model Architecture", "2.1", "Overall Model Architecture"),
    ("2.2.2. LSTM Encoder", "2.2", "LSTM Encoder"),
    ("2.2.3. Bahdanau Attention Mechanism", "2.3", "Bahdanau Attention Mechanism"),
    ("2.2.4. LSTM Decoder", "2.4", "LSTM Decoder"),
    ("2.2.5. Training Configuration", "2.5", "Training Configuration"),
    ("2.2.6. Teacher Forcing Strategy", "2.6", "Teacher Forcing Strategy"),
    ("2.2.7. Model Optimization and Checkpoint Selection", "2.7", "Model Optimization and Checkpoint Selection"),
):
    if number == "2.1":
        nodes.append(section("2.2. Model Architecture and Design"))
    nodes += subsection(number, title, block(heading))

nodes.append(section("2.3. Experimental Results"))
for index, (heading, title) in enumerate((
    ("2.3.1. Evaluation Metrics", "Evaluation Metrics"),
    ("2.3.2. Multi-horizon Evaluation", "Multi-horizon Evaluation"),
    ("2.3.3. Baseline Methods", "Baseline Methods"),
    ("2.3.4. Forecasting Performance by Horizon", "Forecasting Performance by Horizon"),
    ("2.3.5. Performance Across Forecast Horizons", "Performance Across Forecast Horizons"),
    ("2.3.6. Comparison with Baseline Methods", "Comparison with Baseline Methods"),
    ("2.3.7. Attention Ablation (24-Hour Input)", "Attention Ablation (24-Hour Input)"),
    ("2.3.8. Forecast Visualization", "Forecast Visualization"),
    ("2.3.9. Limitations and Discussion", "Limitations and Discussion"),
), 1):
    contents = block(heading)
    if index == 7:
        contents.extend([
            image_paragraph(ROOT.parent / "outputs/figures/attention_heatmap.png", "rId105", 105),
            paragraph("Figure 2.3. Mean attention weights; color spans about 0.041 to 0.044, while uniform weight is 0.0417.", "caption"),
        ])
    if index == 8:
        contents = contents[:3]
    if index == 6:
        contents.extend([
            paragraph("A direct five-output Ridge regression uses the same flattened 24 × 19 historical inputs as the LSTM. It was fitted on 10,404 training windows; alpha was selected from 0.1, 1, 10, 100 and 1000 by minimum validation MSE on 2,603 windows. Alpha 0.1 was selected (validation MSE 0.2503). Both models were evaluated on the same 2,469 test origins, inverse-scaled and clipped at zero."),
            table([["Learned model", "Pooled MAE", "Pooled RMSE", "Pooled R²"],
                   ["Direct Ridge", "51.23", "75.13", "0.8788"],
                   ["Saved Bahdanau LSTM", "42.73", "65.87", "0.9069"]]),
            paragraph("The LSTM reduces test MAE by 8.50 rentals (16.6%) relative to Ridge. This compares the complete nonlinear sequence model with a linear control; it does not isolate attention. Their objectives and tuning budgets also differ. The calculation is reproducible with scripts/analyze_errors.py."),
        ])
    if index == 8:
        contents.extend([
            paragraph("We grouped all 12,345 test predictions by actual target hour and demand. These target properties were used only for error analysis, never as model inputs. Rush hours are 07:00–09:00 and 17:00–19:00. High demand exceeds 234 rentals, the training-row 75th percentile."),
            table([["Target condition", "N", "Ridge MAE", "LSTM MAE", "LSTM bias"],
                   ["Rush hours", "3,108", "82.92", "75.98", "-0.49"],
                   ["Other hours", "9,237", "40.57", "31.54", "+3.14"],
                   ["Weekend", "3,834", "51.39", "41.32", "+5.12"],
                   ["Weekday", "8,511", "51.16", "43.37", "+0.92"],
                   ["High demand (>234)", "5,227", "67.47", "59.49", "-20.10"],
                   ["Other demand", "7,118", "39.31", "30.43", "+18.62"]]),
            paragraph("The LSTM has lower MAE in every group, but rush-hour MAE is 75.98 versus 31.54 at other hours. It underpredicts the high-demand group by 20.10 rentals on average. Target-conditioned bias also reflects conditioning on observed outcomes and is not a causal explanation. Overlapping forecasts are not independent observations. Full results are in outputs/diagnostics/error_groups.csv."),
        ])
    if index == 9:
        contents = [item for item in contents if not text_of(item).startswith("An earlier exploratory daily-data run")]
    nodes += subsection(f"3.{index}", title, contents)

for node in nodes:
    if node.tag != q(W, "p"):
        continue
    for run in node.iter(q(W, "t")):
        if run.text:
            run.text = run.text.replace("Figure 2.2. Rental distribution", "Figure 2.1. Rental distribution")
            run.text = run.text.replace("Figure 2.3. Simplified LSTM", "Figure 2.2. Simplified LSTM")
            run.text = run.text.replace("Figure 2.5. Test forecasts", "Figure 2.4. Test forecasts")


with ZipFile(SOURCE) as zin:
    source_xml = zin.read("word/document.xml")
    document = ET.fromstring(source_xml)
    body = document.find(q(W, "body"))
    children = list(body)
    start = next(i for i, node in enumerate(children) if node.tag == q(W, "p") and text_of(node).startswith("2. Task 2"))
    end = next(i for i, node in enumerate(children) if node.tag == q(W, "p") and text_of(node).startswith("3. Task 3"))
    for node in children[start + 1:end]:
        body.remove(node)
    for offset, node in enumerate(nodes, 1):
        body.insert(start + offset, node)

    # The supplied template already has a References section after all tasks.
    refs_heading = next(node for node in body if node.tag == q(W, "p") and text_of(node) == "References")
    refs_at = list(body).index(refs_heading) + 1
    placeholder = list(body)[refs_at]
    if placeholder.tag == q(W, "p") and text_of(placeholder).startswith("List all references cited"):
        body.remove(placeholder)
    references = [
        "Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5W894.",
        "Hochreiter, S., and Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780. DOI: 10.1162/neco.1997.9.8.1735.",
        "Sutskever, I., Vinyals, O., and Le, Q. V. (2014). Sequence to sequence learning with neural networks. NeurIPS 27.",
        "Bahdanau, D., Cho, K., and Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. arXiv:1409.0473.",
        "Luong, M.-T., Pham, H., and Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. EMNLP 2015.",
        "Nash, J. E., and Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I. Journal of Hydrology, 10(3), 282–290.",
    ]
    for offset, reference in enumerate(references):
        body.insert(refs_at + offset, paragraph(f"{offset + 1}. {reference}"))

    xml = ET.tostring(document, encoding="utf-8", xml_declaration=True)
    # ElementTree drops declarations used only in mc:Ignorable; Word needs them.
    source_root_start = source_xml.index(b"<w:document")
    source_root_end = source_xml.index(b">", source_root_start)
    namespaces = re.findall(rb'xmlns:([\w-]+)="([^"]+)"', source_xml[source_root_start:source_root_end])
    root_end = xml.index(b">", xml.index(b"<w:document"))
    root_tag = xml[:root_end]
    missing = b"".join(b' xmlns:' + prefix + b'="' + uri + b'"' for prefix, uri in namespaces
                       if b'xmlns:' + prefix + b'=' not in root_tag)
    xml = xml[:root_end] + missing + xml[root_end:]

    rels = ET.fromstring(zin.read("word/_rels/document.xml.rels"))
    images = (("rId100", ROOT.parent / "outputs/figures/eda_overview.png"),
              ("rId101", ROOT.parent / "outputs/figures/forecast_comparison.png"),
              ("rId103", ROOT.parent / "outputs/figures/architecture_overview.png"),
              ("rId105", ROOT.parent / "outputs/figures/attention_heatmap.png"))
    for rel_id, image_path in images:
        relation = ET.SubElement(rels, q(PKG_R, "Relationship"))
        relation.set("Id", rel_id)
        relation.set("Type", R + "/image")
        relation.set("Target", "media/" + image_path.name)
    types = ET.fromstring(zin.read("[Content_Types].xml"))
    if not any(item.get("Extension") == "png" for item in types):
        item = ET.SubElement(types, q(CT, "Default"))
        item.set("Extension", "png")
        item.set("ContentType", "image/png")
    with ZipFile(DEST, "w", ZIP_DEFLATED) as zout:
        for member in zin.infolist():
            content = {"word/document.xml": xml,
                       "word/_rels/document.xml.rels": ET.tostring(rels, encoding="utf-8", xml_declaration=True),
                       "[Content_Types].xml": ET.tostring(types, encoding="utf-8", xml_declaration=True)}.get(
                           member.filename, zin.read(member.filename))
            zout.writestr(member, content)
        for _, image_path in images:
            zout.write(image_path, "word/media/" + image_path.name)

print(DEST)
