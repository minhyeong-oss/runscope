import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const baseDir = ".";
const derivedDir = path.join(baseDir, "work", "fukuchi_derived");
const outputDir = path.join(baseDir, "outputs");
const previewDir = path.join(baseDir, "work", "fukuchi_previews");
const fontFamily = "Arial";

function ruledOutline(innerColor = "#D9E0EA", outlineColor = "#A9B8CC") {
  const inner = { style: "thin", color: innerColor };
  const edge = { style: "thin", color: outlineColor };
  return {
    insideHorizontal: inner,
    top: edge,
    bottom: edge,
    left: edge,
    right: edge,
  };
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        quoted = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length || row.length) {
    row.push(field.replace(/\r$/, ""));
    rows.push(row);
  }
  return rows;
}

function coerce(value) {
  if (value === "") return null;
  if (value === "True") return true;
  if (value === "False") return false;
  if (/^-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(value)) return Number(value);
  if (value.startsWith("=")) return `'${value}`;
  return value;
}

async function loadCsv(name) {
  const text = await fs.readFile(path.join(derivedDir, name), "utf8");
  const parsed = parseCsv(text);
  const headers = parsed[0];
  const rows = parsed.slice(1).filter((row) => row.some((cell) => cell !== ""));
  return { headers, rows: rows.map((row) => headers.map((_, i) => coerce(row[i] ?? ""))) };
}

function columnName(indexOneBased) {
  let n = indexOneBased;
  let result = "";
  while (n > 0) {
    n -= 1;
    result = String.fromCharCode(65 + (n % 26)) + result;
    n = Math.floor(n / 26);
  }
  return result;
}

function widthFor(header, values) {
  const lower = header.toLowerCase();
  if (lower.includes("file") || lower.includes("reason") || lower.includes("interpretation")) return 34;
  if (lower.includes("label_rule") || lower.includes("four_stage")) return 42;
  if (lower.includes("dataset") || lower.includes("metric_label")) return 28;
  const sample = values.slice(0, 250).map((v) => (v == null ? 0 : String(v).length));
  const longest = Math.max(header.length, ...sample, 8);
  return Math.min(26, Math.max(10, longest + 2));
}

function formatColumn(range, header) {
  const lower = header.toLowerCase();
  if (lower.includes("time_s") || lower.endsWith("_s") || lower.includes("duration_s") || lower.includes("interval_s")) {
    range.format.numberFormat = "0.0000";
  } else if (lower.includes("_ms")) {
    range.format.numberFormat = "0.0";
  } else if (lower.includes("pct") || lower.includes("percent") || lower.includes("fraction")) {
    range.format.numberFormat = "0.00";
  } else if (lower.includes("frame") || lower.includes("rows") || lower.includes("columns") || lower === "contact_index" || lower === "subject_number" || lower === "fold_5" || lower === "n_subjects") {
    range.format.numberFormat = "0";
  } else if (lower.includes("angle") || lower.includes("grf") || lower.includes("cadence") || lower.includes("height") || lower.includes("mass") || lower.includes("mean") || lower.includes("median") || lower.includes("q0") || lower.includes("q1") || lower.includes("q2") || lower.includes("q7") || lower.includes("q9") || lower.includes("value") || lower.includes("distance") || lower.includes("speed_m_s")) {
    range.format.numberFormat = "0.000";
  }
}

function styleTitle(sheet, title, note) {
  sheet.showGridLines = false;
  sheet.getRange("A2").values = [[title]];
  sheet.getRange("A2").format.font = { name: fontFamily, size: 14, bold: true, color: "#172033" };
  sheet.getRange("A3").values = [[note]];
  sheet.getRange("A3").format.font = { name: fontFamily, size: 9, italic: true, color: "#5B6475" };
  sheet.getRange("A3:AZ3").format.borders = { bottom: { style: "thin", color: "#BCC5D3" } };
}

function writeDataSheet(workbook, config) {
  const { name, title, note, data, columns, tableName, freezeColumns = 2 } = config;
  const sheet = workbook.worksheets.add(name);
  styleTitle(sheet, title, note);
  const selected = columns ?? data.headers;
  const indices = selected.map((header) => data.headers.indexOf(header));
  if (indices.some((idx) => idx < 0)) {
    throw new Error(`Missing expected column in ${name}`);
  }
  const body = data.rows.map((row) => indices.map((idx) => row[idx]));
  const matrix = [selected, ...body];
  const startRow = 5;
  const endRow = startRow + matrix.length - 1;
  const endCol = columnName(selected.length);
  const target = sheet.getRange(`A${startRow}:${endCol}${endRow}`);
  target.values = matrix;
  target.format.font = { name: fontFamily, size: 9, color: "#1F2937" };
  target.format.verticalAlignment = "center";
  sheet.getRange(`A${startRow}:${endCol}${startRow}`).format = {
    fill: "#203A5F",
    font: { name: fontFamily, size: 9, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { bottom: { style: "medium", color: "#172033" } },
  };
  sheet.getRange(`A${startRow}:${endCol}${startRow}`).format.rowHeight = 34;
  sheet.getRange(`A${startRow}:${endCol}${endRow}`).format.borders = {
    insideHorizontal: { style: "thin", color: "#E4E9F0" },
  };
  selected.forEach((header, idx) => {
    const col = columnName(idx + 1);
    const colRange = sheet.getRange(`${col}${startRow + 1}:${col}${endRow}`);
    colRange.format.columnWidth = widthFor(header, body.map((row) => row[idx]));
    formatColumn(colRange, header);
  });
  sheet.freezePanes.freezeRows(startRow);
  sheet.freezePanes.freezeColumns(freezeColumns);
  const table = sheet.tables.add(`A${startRow}:${endCol}${endRow}`, true, tableName);
  table.showBandedColumns = false;
  table.showFilterButton = true;
  return { sheet, startRow, endRow, selected };
}

function columnRangeFor(result, header) {
  const index = result.selected.indexOf(header);
  if (index < 0) return null;
  const col = columnName(index + 1);
  return result.sheet.getRange(`${col}${result.startRow + 1}:${col}${result.endRow}`);
}

function addStatusFormatting(result, header, rules) {
  const range = columnRangeFor(result, header);
  if (!range) return;
  for (const rule of rules) {
    range.conditionalFormats.add("containsText", {
      text: rule.text,
      format: { fill: rule.fill, font: { color: rule.color, bold: rule.bold ?? false } },
    });
  }
}

const summaryData = JSON.parse(await fs.readFile(path.join(derivedDir, "summary.json"), "utf8"));
const manifest = await loadCsv("subject_manifest.csv");
const events = await loadCsv("gait_events.csv");
const fileQc = await loadCsv("file_qc.csv");
const references = await loadCsv("reference_metrics.csv");
const participantLabels = await loadCsv("participant_metric_labels.csv");
const cases = await loadCsv("case_examples.csv");

const workbook = Workbook.create();
const summary = workbook.worksheets.add("요약");
summary.getRange("A1:L54").format.verticalAlignment = "center";
summary.getRange("A1:L54").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
styleTitle(summary, "RunScope용 Fukuchi 데이터 처리 결과", "4단계 이벤트·참가자 분할·속도별 탐색 기준을 한 파일에서 검토합니다.");
summary.tabColor = "#203A5F";

const cards = [
  ["A5:B6", "참가자", summaryData.subjects, "명"],
  ["D5:E6", "기본 조건", summaryData.primary_conditions, "participant × speed"],
  ["G5:H6", "완전 접촉", summaryData.detected_contact_events, "건"],
  ["J5:K6", "유효 cycle", summaryData.valid_cycles, "건"],
  ["A8:B9", "추출 good 사례", summaryData.good_extraction_events, "자세 good 아님"],
  ["D8:E9", "추출 review", summaryData.review_required_events, "QC 확인"],
  ["G8:H9", "속도 중복 조건", summaryData.cross_speed_duplicate_conditions, "raw 기준 제외"],
  ["J8:K9", "고정 분할", "27 / 6 / 6", "train / val / test"],
];
for (const [address, label, value, note] of cards) {
  const range = summary.getRange(address);
  range.format = {
    fill: "#EDF3FA",
    font: { name: fontFamily, size: 10, color: "#172033" },
    borders: { preset: "outside", style: "thin", color: "#A9B8CC" },
    verticalAlignment: "center",
  };
  const [start] = address.split(":");
  const match = start.match(/([A-Z]+)(\d+)/);
  const col = match[1];
  const row = Number(match[2]);
  summary.getRange(`${col}${row}`).values = [[label]];
  summary.getRange(`${col}${row}`).format.font = { name: fontFamily, size: 9, bold: true, color: "#365B84" };
  summary.getRange(`${col}${row + 1}`).values = [[value]];
  summary.getRange(`${col}${row + 1}`).format.font = { name: fontFamily, size: 14, bold: true, color: "#172033" };
  const noteCol = columnName((col.charCodeAt(0) - 64) + 1);
  summary.getRange(`${noteCol}${row + 1}`).values = [[note]];
  summary.getRange(`${noteCol}${row + 1}`).format.font = { name: fontFamily, size: 8, color: "#5B6475" };
}

summary.getRange("A12").values = [["바로 이렇게 사용"]];
summary.getRange("A12:K12").format = { fill: "#203A5F", font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" } };
summary.getRange("A13:C18").values = [
  ["순서", "작업", "기준"],
  [1, "참가자 분리", "split 또는 fold_5를 사용하고 같은 사람의 속도·좌우를 함께 둡니다."],
  [2, "이벤트 학습", "eligible_for_reference=true와 good_extraction_case를 우선 사용합니다."],
  [3, "4단계 라벨", "IC → AP GRF zero → TO → 동일 발 다음 IC 순서로 만듭니다."],
  [4, "기준 비교", "현재 속도와 같은 speed_code의 q10–q90을 일반 범위 후보로 씁니다."],
  [5, "화면 문구", "typical/deviation을 good/bad 또는 진단으로 표시하지 않습니다."],
];
summary.getRange("A13:C18").format.borders = ruledOutline();
summary.getRange("A13:C18").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
summary.getRange("A13:C13").format = { fill: "#5B7598", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A13").format.columnWidth = 10;
summary.getRange("B13").format.columnWidth = 20;
summary.getRange("C13").format.columnWidth = 62;

summary.getRange("A21").values = [["4단계 operational label"]];
summary.getRange("A21:G21").format = { fill: "#203A5F", font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" } };
summary.getRange("A22:G26").values = [
  ["단계", "한국어", "시작", "종료", "물리 기준", "대표 열", "주의"],
  [1, "착지", "IC", "IC 이벤트", "Fy 20 N 상향 교차", "ic_time_s", "한 시점"],
  [2, "버티기", "IC", "추진 시작", "Fx 음→양 교차 전", "support_duration_s", "제동·지지"],
  [3, "밀어내기", "추진 시작", "TO", "Fx 음→양 교차 후", "propulsion_duration_s", "추진"],
  [4, "회수", "TO", "동일 발 다음 IC", "비접촉 swing", "recovery_duration_s", "같은 발 기준"],
];
summary.getRange("A22:G26").format.borders = ruledOutline();
summary.getRange("A22:G26").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
summary.getRange("A22:G22").format = { fill: "#5B7598", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };

function refValue(speed, metric, field) {
  const hi = references.headers.indexOf(field);
  const si = references.headers.indexOf("speed_code");
  const mi = references.headers.indexOf("metric_code");
  const row = references.rows.find((r) => r[si] === speed && r[mi] === metric);
  return row ? row[hi] : null;
}

summary.getRange("A29").values = [["속도별 핵심 탐색 기준"]];
summary.getRange("A29:G29").format = { fill: "#203A5F", font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" } };
const referenceHighlights = [["속도", "cadence 중앙값 (spm)", "stance 중앙값 (ms)", "knee IC q10", "knee IC q90", "support knee max q10", "support knee max q90"]];
for (const speed of ["T25", "T35", "T45"]) {
  referenceHighlights.push([
    speed,
    refValue(speed, "cadence_spm", "median"),
    refValue(speed, "stance_time_ms", "median"),
    refValue(speed, "knee_angle_ic_z_deg", "q10_typical_low"),
    refValue(speed, "knee_angle_ic_z_deg", "q90_typical_high"),
    refValue(speed, "max_knee_angle_z_support_deg", "q10_typical_low"),
    refValue(speed, "max_knee_angle_z_support_deg", "q90_typical_high"),
  ]);
}
summary.getRange("A30:G33").values = referenceHighlights;
summary.getRange("A30:G33").format.borders = ruledOutline();
summary.getRange("A30:G33").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
summary.getRange("A30:G30").format = { fill: "#5B7598", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("B31:G33").format.numberFormat = "0.00";

summary.getRange("A36").values = [["원본에서 반드시 표시할 QC"]];
summary.getRange("A36:F36").format = { fill: "#203A5F", font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" } };
summary.getRange("A37:C43").values = [
  ["문제", "대상", "행동"],
  ["속도 간 TXT 완전 중복", "RBDS029·030·032의 9조건", "raw 속도 기준에서 제외; 필요 시 C3D 재처리"],
  ["짧은 기록", "RBDS037 T35, 13.33초", "event count 직접 비교 금지"],
  ["C3D만 존재", "RBDS006·007 T30", "기본 분석 제외"],
  ["왼쪽 kinetic 손상", "RBDS036–039", "L GRF·moment·power 기준 제외"],
  ["C3D 파일명 불일치", "RBDS003–009, 28개", "참가자 번호를 정수로 매칭"],
  ["성별 불균형", "남 38명·여 1명", "성별 일반화 주장 금지"],
];
summary.getRange("A37:C43").format.borders = ruledOutline();
summary.getRange("A37:C43").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
summary.getRange("A37:C37").format = { fill: "#5B7598", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };

summary.getRange("A46").values = [["good/bad를 구분하는 올바른 방식"]];
summary.getRange("A46:F46").format = { fill: "#203A5F", font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" } };
summary.getRange("A47:D52").values = [
  ["분류", "데이터 열", "의미", "사용"],
  ["good_extraction_case", "qc_label", "이벤트 추출 QC 통과", "학습·기준선 후보"],
  ["review_required", "qc_label", "끝부분·중복 등 확인 필요", "디버깅"],
  ["typical_candidate", "reference_band_status", "속도별 q10–q90", "일반 범위 후보"],
  ["deviation_review", "reference_band_status", "q05 미만 또는 q95 초과", "추가 확인"],
  ["Injury", "metadata", "과거 부상 이력", "good/bad 목표로 사용 금지"],
];
summary.getRange("A47:D52").format.borders = ruledOutline();
summary.getRange("A47:D52").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
summary.getRange("A47:D47").format = { fill: "#5B7598", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A2").format.font = { name: fontFamily, size: 14, bold: true, color: "#172033" };
summary.getRange("A3").format.font = { name: fontFamily, size: 9, italic: true, color: "#5B6475" };
summary.getRange("D1:L54").format.columnWidth = 16;
summary.getRange("A1:C54").format.columnWidth = 19;
summary.getRange("K1:L54").format.columnWidth = 14;

const manifestSheet = writeDataSheet(workbook, {
  name: "참가자_조건",
  title: "참가자·속도 조건 manifest",
  note: "최신 39명 metadata와 실제 파일 존재 여부를 결합했습니다. 같은 참가자의 모든 조건은 동일 split/fold에 있습니다.",
  data: manifest,
  tableName: "SubjectManifestTable",
  freezeColumns: 3,
});
addStatusFormatting(manifestSheet, "cross_speed_duplicate_txt", [
  { text: "TRUE", fill: "#FDE8E7", color: "#A61B1B", bold: true },
]);
addStatusFormatting(manifestSheet, "analysis_eligible", [
  { text: "FALSE", fill: "#FFF1CC", color: "#7A4E00", bold: true },
]);

const eventColumns = [
  "subject_id", "speed_code", "contact_index", "foot_side", "qc_label", "qc_reasons", "eligible_for_reference",
  "ic_force_frame", "ic_time_s", "propulsion_start_force_frame", "propulsion_start_time_s", "to_force_frame", "to_time_s",
  "next_same_foot_ic_force_frame", "next_same_foot_ic_time_s", "stance_duration_s", "support_duration_s", "propulsion_duration_s",
  "recovery_duration_s", "step_interval_s", "stride_duration_s", "flight_time_to_next_contact_s", "peak_vgrf_bw",
  "propulsion_start_pct_stance", "toe_off_pct_gait_cycle", "foot_pelvis_x_cm", "foot_pelvis_height_pct",
  "side_assignment_confidence", "source_force_file", "source_marker_file",
];
const eventSheet = writeDataSheet(workbook, {
  name: "4단계_이벤트",
  title: "4단계 gait events",
  note: "착지=IC, 버티기=IC~AP GRF 전환, 밀어내기=전환~TO, 회수=TO~동일 발 다음 IC입니다.",
  data: events,
  columns: eventColumns,
  tableName: "GaitEventsTable",
  freezeColumns: 4,
});
addStatusFormatting(eventSheet, "qc_label", [
  { text: "good_extraction_case", fill: "#E5F3EA", color: "#17613A", bold: true },
  { text: "review_required", fill: "#FDE8E7", color: "#A61B1B", bold: true },
]);

const participantColumns = [
  "subject_id", "speed_code", "metric_code", "metric_label", "phase", "value", "unit", "source",
  "reference_band_status", "direction", "typical_low", "typical_high", "deviation_low", "deviation_high",
  "good_bad_interpretation_ko",
];
const participantSheet = writeDataSheet(workbook, {
  name: "참가자_지표",
  title: "참가자별 속도·지표와 reference label",
  note: "좌우를 참가자 내부에서 평균한 뒤 속도별 reference와 비교했습니다. label은 진단이 아니라 검토 우선순위입니다.",
  data: participantLabels,
  columns: participantColumns,
  tableName: "ParticipantMetricsTable",
  freezeColumns: 3,
});
addStatusFormatting(participantSheet, "reference_band_status", [
  { text: "typical_candidate", fill: "#E5F3EA", color: "#17613A" },
  { text: "borderline", fill: "#FFF1CC", color: "#7A4E00" },
  { text: "deviation_review", fill: "#FDE8E7", color: "#A61B1B", bold: true },
]);

const referenceSheet = writeDataSheet(workbook, {
  name: "속도별_기준",
  title: "속도별 participant-level reference bands",
  note: "좌우나 수백 event를 독립 표본으로 세지 않고 참가자 한 명을 한 표본으로 계산했습니다.",
  data: references,
  tableName: "ReferenceBandsTable",
  freezeColumns: 3,
});
addStatusFormatting(referenceSheet, "reference_status", [
  { text: "small_sample", fill: "#FFF1CC", color: "#7A4E00", bold: true },
  { text: "insufficient", fill: "#FDE8E7", color: "#A61B1B", bold: true },
]);

const caseSheet = writeDataSheet(workbook, {
  name: "사례",
  title: "good extraction·review·deviation 사례",
  note: "추출 품질 사례와 통계적 deviation 사례를 분리했습니다. 어떤 행도 임상적 good/bad 판정이 아닙니다.",
  data: cases,
  tableName: "CaseExamplesTable",
  freezeColumns: 2,
});
addStatusFormatting(caseSheet, "case_category", [
  { text: "good_event_extraction", fill: "#E5F3EA", color: "#17613A" },
  { text: "review_event_extraction", fill: "#FFF1CC", color: "#7A4E00" },
  { text: "biomechanical_deviation_review", fill: "#FDE8E7", color: "#A61B1B", bold: true },
]);

const method = workbook.worksheets.add("방법_QC");
method.getRange("A1:N130").format.font = { name: fontFamily, size: 9, color: "#1F2937" };
styleTitle(method, "방법·QC·출처", "원본은 수정하지 않았고 파생 파일만 생성했습니다.");
method.tabColor = "#8091A8";
method.getRange("A5:C9").values = [
  ["항목", "값", "설명"],
  ["Dataset", "Fukuchi Running Biomechanics Dataset", "현재 archive 39명"],
  ["Metadata", "39452932_RBDSinfo.txt", "420행·50열 최신본"],
  ["DOI", "https://doi.org/10.6084/m9.figshare.4543435", "Figshare archive"],
  ["Paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC5426356/", "Fukuchi et al., PeerJ 2017"],
];
method.getRange("A5:C5").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
method.getRange("A5:C9").format.borders = ruledOutline();

method.getRange("A12:D17").values = [
  ["처리 단계", "규칙", "출력", "검증"],
  ["Force filter", "Visual3D 동등 10 Hz bidirectional Butterworth", "Fx·Fy filtered", "8515 완전 접촉"],
  ["IC / TO", "Fy 20 N 상향 / 하향 교차, 선형보간", "event time·frame", "stance 0.177–0.357 s"],
  ["추진 시작", "stance 20–80%의 Fx 음→양 교차", "propulsion_start", "8515/8515 교차 검출"],
  ["좌우 발", "COP와 heel/MT marker 거리", "R / L", "모든 event high confidence·완전 교대"],
  ["Reference", "participant×speed에서 좌우 평균 후 백분위", "q05·q10·median·q90·q95", "속도별 participant count 표시"],
];
method.getRange("A12:D12").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
method.getRange("A12:D17").format.borders = ruledOutline();

method.getRange("A20:C26").values = [
  ["제약", "영향", "처리"],
  ["영상 없음", "카메라 모델 직접 학습 불가", "이벤트 논리·기준선 검증에 사용"],
  ["상체 marker 없음", "trunk lean 계산 불가", "다른 데이터 또는 자체 라벨 필요"],
  ["38M / 1F", "성별 일반화 제한", "성별 성능 주장 금지"],
  ["029·030·032 TXT 중복", "속도별 raw 지표 왜곡", "9조건 raw reference 제외"],
  ["036–039 L kinetics 손상", "왼쪽 GRF·moment·power 무효", "각도는 사용, kinetic 제외"],
  ["Injury는 과거 이력", "good/bad target 오해 위험", "목표 라벨 사용 금지"],
];
method.getRange("A20:C20").format = { fill: "#203A5F", font: { name: fontFamily, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
method.getRange("A20:C26").format.borders = ruledOutline();

method.getRange("A29").values = [["조건별 파일 QC"]];
method.getRange("A29:N29").format = { fill: "#203A5F", font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" } };
const fileQcStart = 30;
const fileQcEnd = fileQcStart + fileQc.rows.length;
const fileQcEndCol = columnName(fileQc.headers.length);
method.getRange(`A${fileQcStart}:${fileQcEndCol}${fileQcEnd}`).values = [fileQc.headers, ...fileQc.rows];
method.getRange(`A${fileQcStart}:${fileQcEndCol}${fileQcEnd}`).format.font = { name: fontFamily, size: 9, color: "#1F2937" };
method.getRange(`A${fileQcStart}:${fileQcEndCol}${fileQcEnd}`).format.borders = { insideHorizontal: { style: "thin", color: "#E4E9F0" } };
method.getRange(`A${fileQcStart}:${fileQcEndCol}${fileQcStart}`).format = { fill: "#5B7598", font: { name: fontFamily, size: 9, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
method.tables.add(`A${fileQcStart}:${fileQcEndCol}${fileQcEnd}`, true, "FileQcTable");
fileQc.headers.forEach((header, idx) => {
  const col = columnName(idx + 1);
  const colRange = method.getRange(`${col}${fileQcStart + 1}:${col}${fileQcEnd}`);
  colRange.format.columnWidth = widthFor(header, fileQc.rows.map((row) => row[idx]));
  formatColumn(colRange, header);
});
method.getRange("A2").format.font = { name: fontFamily, size: 14, bold: true, color: "#172033" };
method.getRange("A3").format.font = { name: fontFamily, size: 9, italic: true, color: "#5B6475" };
method.getRange("A1:D28").format.verticalAlignment = "center";
method.getRange("A1").format.columnWidth = 22;
method.getRange("B1").format.columnWidth = 46;
method.getRange("C1:D28").format.columnWidth = 34;
method.freezePanes.freezeRows(fileQcStart);
method.freezePanes.freezeColumns(2);

workbook.recalculate();

const summaryCheck = await workbook.inspect({
  kind: "table",
  range: "요약!A1:L54",
  include: "values,formulas",
  tableMaxRows: 60,
  tableMaxCols: 12,
  maxChars: 10000,
});
const errorCheck = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});

await fs.mkdir(previewDir, { recursive: true });
const previewSpecs = [
  ["요약", "A1:L54"],
  ["참가자_조건", "A1:Z24"],
  ["4단계_이벤트", "A1:AD24"],
  ["참가자_지표", "A1:O24"],
  ["속도별_기준", "A1:W35"],
  ["사례", "A1:H35"],
  ["방법_QC", "A1:N42"],
];
for (const [sheetName, range] of previewSpecs) {
  const preview = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  const safe = sheetName.replace(/[^A-Za-z0-9가-힣_-]/g, "_");
  await fs.writeFile(path.join(previewDir, `${safe}.png`), new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
const workbookPath = path.join(outputDir, "RunScope_Fukuchi_processed.xlsx");
await output.save(workbookPath);

const copies = [
  ["subject_manifest.csv", "RunScope_Fukuchi_subject_manifest.csv"],
  ["gait_events.csv", "RunScope_Fukuchi_gait_events.csv"],
  ["reference_metrics.csv", "RunScope_Fukuchi_reference_metrics.csv"],
  ["subject_metrics.csv", "RunScope_Fukuchi_subject_metrics.csv"],
  ["participant_metric_labels.csv", "RunScope_Fukuchi_participant_metric_labels.csv"],
  ["case_examples.csv", "RunScope_Fukuchi_case_examples.csv"],
  ["file_qc.csv", "RunScope_Fukuchi_file_qc.csv"],
];
for (const [source, target] of copies) {
  await fs.copyFile(path.join(derivedDir, source), path.join(outputDir, target));
}
await fs.copyFile(path.join(baseDir, "work", "fukuchi_action_guide.md"), path.join(outputDir, "RunScope_Fukuchi_action_guide.md"));

console.log(JSON.stringify({
  workbookPath,
  summaryInspect: summaryCheck.ndjson,
  formulaErrors: errorCheck.ndjson,
  previews: previewSpecs.map(([sheetName]) => path.join(previewDir, `${sheetName}.png`)),
}, null, 2));
