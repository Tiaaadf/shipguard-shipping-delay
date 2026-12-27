$(function () {
  const metricsData = JSON.parse($("#initial-metrics").text() || "{}");
  const charts = {};
  let currentTab = "overview";
  let currentLang = localStorage.getItem("shipguard-lang") === "id" ? "id" : "en";
  let lastBatchCsv = "";
  let lastBatchData = null;
  let lastBatchWasSample = null;
  let hasSingleResult = false;

  const I18N = {
    en: {
      brand_sub: "Logistics AI",
      nav_group_dash: "DASHBOARDS",
      nav_group_pred: "PREDICTION TOOLS",
      nav_overview: "Overview",
      nav_analytics: "Model Analytics",
      nav_predict: "Predict & SHAP",
      nav_batch: "Batch CSV Scan",
      sb_active_models: "Active Models",
      sb_dataset_note: "DataCo Supply Chain • 180,519 rows",
      top_badge: "Leakage-Free Pipeline",
      theme_dark: "Dark",
      theme_light: "Light",
      hero_title: "ShipGuard Delay Control",
      hero_desc: "Pre-shipment delay risk intelligence across <strong>180,519 DataCo orders</strong> using <strong>Tabular ResNet</strong>, <strong>CatBoost</strong>, and real-time <strong>SHAP</strong>.",
      hero_cta_predict: "Predict Order →",
      hero_cta_analytics: "View Analytics",
      ov_auc_label: "Ensemble ROC-AUC (Test Set)",
      ov_f1_lift: "↑ +4.27% F1 lift over standalone models",
      ov_ring_acc: "Accuracy",
      ov_ring_title: "Test Set Accuracy",
      ov_ring_sub: "27,078 unseen orders (15% split)",
      ov_mode_eyebrow: "Late Rate by Mode",
      ov_mode_sub: "Peak historical risk (First Class)",
      ov_f1_eyebrow: "Ensemble F1-Score",
      ov_f1_sub: "Tabular ResNet 18-epoch convergence",
      ov_shap_eyebrow: "Global SHAP Drivers",
      ov_shap_stat: "25 Features",
      ov_shap_sub: "Mean |SHAP| on 2,000 test orders",
      ov_details: "Details →",
      pred_title: "Single Order Delay Risk Prediction",
      pred_lead: "Evaluate pre-shipment delay probability before dispatch with side-by-side 3-model scoring and real-time TreeSHAP explanations.",
      pred_presets: "Quick scenarios:",
      preset_high: "First Class (High Risk)",
      preset_med: "Second Class",
      preset_low: "Standard Class (Safe)",
      form_head: "Order Details (Pre-Shipment)",
      form_hint: "Auto-syncs with SLA schedule",
      f_model: "Prediction Model",
      f_mode: "Shipping Mode",
      f_sched: "Scheduled Ship Days",
      f_market: "Target Market",
      f_region: "Order Region",
      f_country: "Order Country",
      f_payment: "Payment Type",
      f_segment: "Customer Segment",
      f_origin: "Origin Country",
      f_dept: "Department",
      f_cat: "Product Category",
      f_qty: "Quantity",
      f_price: "Unit Price ($)",
      f_disc: "Discount Rate (0–0.25)",
      f_profit: "Profit Ratio (-1 to 0.5)",
      f_hour: "Order Hour (0–23)",
      f_dow: "Order Day (0=Mon .. 6=Sun)",
      f_month: "Order Month (1–12)",
      f_total: "Estimated Total ($)",
      btn_predict: "Predict Delay Risk",
      btn_analyzing: "Analyzing...",
      res_head: "Risk Assessment",
      res_empty: "Click <strong>Predict Delay Risk</strong> or pick a quick scenario above to run a prediction.",
      res_prob_label: "Delay Probability",
      res_threshold: "threshold",
      shap_head: "Explainable AI — Live SHAP",
      shap_legend: "Plum (+): delay risk • Emerald (-): on-time",
      shap_empty: "Per-feature SHAP contributions for this order will appear after running a prediction.",
      rec_head: "Operational Recommendations",
      rec_hint: "Automated mitigation guidance",
      rec_empty: "No recommendations yet.",
      err_conn: "Connection error:",
      batch_title: "Batch Order Scanner (CSV)",
      batch_lead: "Upload a CSV file containing multiple orders (up to 5,000 rows) to score delay risk in bulk and export results.",
      batch_dl_sample: "Download Sample CSV (25 Orders)",
      batch_choose: "Choose an orders CSV file...",
      batch_scan: "Scan CSV",
      batch_quick: "Quick Test with Sample CSV",
      batch_err_nofile: "Please choose a CSV file first, or click Quick Test with Sample CSV.",
      batch_err_fail: "Failed to process CSV:",
      bkpi_total: "Total Orders",
      bkpi_late: "Predicted Late",
      bkpi_high: "High Risk (≥70%)",
      bkpi_avg: "Avg Delay Prob",
      bchart_split: "Scan Outcome Breakdown",
      bchart_mode: "Predicted Late Rate by Shipping Mode",
      bchart_mode_hint: "% Late Risk",
      btbl_head: "Prediction Results Table (Up to 100 preview rows)",
      btbl_export: "Export Results CSV",
      col_mode: "Shipping Mode",
      col_market: "Market",
      col_country: "Country",
      col_cat: "Category",
      col_sched: "Sched Days",
      col_sales: "Sales ($)",
      col_prob: "Delay Prob",
      col_pred: "Prediction",
      col_tier: "Tier",
      col_test_orders: "Test Orders",
      col_actual_late: "Actual Late",
      col_acc: "Accuracy",
      col_config: "Configuration",
      col_time: "Time",
      an_title: "Model Evaluation & Comparison",
      an_lead: "Official test set evaluation across <strong>27,078 unseen orders</strong> (15% stratified split) after strictly removing 4 post-shipment <em>data leakage</em> columns.",
      an_cmp_head: "Test Set Metric Comparison",
      an_shap_head: "Global SHAP — Top 10 Feature Impact",
      an_shap_hint: "Mean |SHAP| across 2,000 test samples",
      an_mode_head: "Ensemble Performance by Shipping Mode",
      an_mode_hint: "Test Set Error Analysis",
      an_tune_head: "Hyperparameter Tuning Log (Validation Set)",
      an_tune_hint: "Validation trials prior to model selection",
      an_plots_head: "Evaluation Visualizations",
      an_plots_hint: "High-resolution plots saved in assets/",
      cap_roc: "ROC & Precision-Recall Curves (Tabular ResNet vs CatBoost vs Ensemble)",
      cap_cm: "Confusion Matrices across 27,078 Test Orders",
      cap_lc: "Tabular ResNet — Training vs Validation Loss, Accuracy & AUC",
      cap_eda: "EDA: Historical Late Delivery Rate by Shipping Mode & Market",
      chart_late: "Late Risk",
      chart_ontime: "On-Time",
      chart_late_rate: "Late Rate",
      kpi_params: "parameters",
      kpi_trees: "Converged at",
      kpi_trees_unit: "trees",
      shap_map: {
        "Shipping Mode": "Shipping Mode",
        Type: "Payment Type",
        "Days for shipment (scheduled)": "Scheduled Days",
        order_hour: "Order Hour",
        is_rush_shipment: "Rush SLA (≤1d)",
        mode_market: "Mode × Market",
      },
    },
    id: {
      brand_sub: "AI Logistik",
      nav_group_dash: "DASBOR",
      nav_group_pred: "ALAT PREDIKSI",
      nav_overview: "Ringkasan",
      nav_analytics: "Analitik Model",
      nav_predict: "Prediksi & SHAP",
      nav_batch: "Pindai CSV Massal",
      sb_active_models: "Model Aktif",
      sb_dataset_note: "DataCo Supply Chain • 180.519 data",
      top_badge: "Pipeline Bebas Leakage",
      theme_dark: "Gelap",
      theme_light: "Terang",
      hero_title: "Kontrol Risiko Pengiriman ShipGuard",
      hero_desc: "Prediksi risiko keterlambatan pra-pengiriman pada <strong>180.519 pesanan DataCo</strong> menggunakan <strong>Tabular ResNet</strong>, <strong>CatBoost</strong>, dan <strong>SHAP</strong> real-time.",
      hero_cta_predict: "Prediksi Pesanan →",
      hero_cta_analytics: "Lihat Analitik",
      ov_auc_label: "Ensemble ROC-AUC (Data Uji)",
      ov_f1_lift: "↑ Kenaikan +4,27% F1 dibanding model tunggal",
      ov_ring_acc: "Akurasi",
      ov_ring_title: "Akurasi Test Set",
      ov_ring_sub: "27.078 pesanan uji (split 15%)",
      ov_mode_eyebrow: "Keterlambatan per Moda",
      ov_mode_sub: "Risiko historis tertinggi (First Class)",
      ov_f1_eyebrow: "F1-Score Ensemble",
      ov_f1_sub: "Konvergensi 18 epoch Tabular ResNet",
      ov_shap_eyebrow: "Faktor Utama SHAP",
      ov_shap_stat: "25 Fitur",
      ov_shap_sub: "Rata-rata |SHAP| pada 2.000 sampel uji",
      ov_details: "Detail →",
      pred_title: "Prediksi Risiko Keterlambatan Pesanan",
      pred_lead: "Evaluasi peluang keterlambatan sebelum barang keluar gudang dengan perbandingan 3 model dan penjelasan TreeSHAP real-time.",
      pred_presets: "Skenario cepat:",
      preset_high: "First Class (Risiko Tinggi)",
      preset_med: "Second Class",
      preset_low: "Standard Class (Aman)",
      form_head: "Detail Pesanan (Pra-Pengiriman)",
      form_hint: "Sinkron otomatis dengan jadwal SLA",
      f_model: "Model Prediksi",
      f_mode: "Moda Pengiriman",
      f_sched: "Jadwal Kirim (Hari)",
      f_market: "Pasar Tujuan",
      f_region: "Wilayah Pesanan",
      f_country: "Negara Tujuan",
      f_payment: "Metode Pembayaran",
      f_segment: "Segmen Pelanggan",
      f_origin: "Negara Asal",
      f_dept: "Departemen",
      f_cat: "Kategori Produk",
      f_qty: "Jumlah Barang",
      f_price: "Harga Satuan ($)",
      f_disc: "Rasio Diskon (0–0,25)",
      f_profit: "Rasio Profit (-1 s.d. 0,5)",
      f_hour: "Jam Pesan (0–23)",
      f_dow: "Hari Pesan (0=Sen .. 6=Min)",
      f_month: "Bulan Pesan (1–12)",
      f_total: "Estimasi Total ($)",
      btn_predict: "Prediksi Risiko Keterlambatan",
      btn_analyzing: "Menganalisis...",
      res_head: "Hasil Penilaian Risiko",
      res_empty: "Klik <strong>Prediksi Risiko Keterlambatan</strong> atau pilih skenario cepat di atas untuk melihat hasil.",
      res_prob_label: "Probabilitas Terlambat",
      res_threshold: "ambang batas",
      shap_head: "Explainable AI — Live SHAP",
      shap_legend: "Plum (+): dorong telat • Hijau (-): tepat waktu",
      shap_empty: "Kontribusi SHAP tiap fitur pada pesanan ini akan muncul setelah prediksi dijalankan.",
      rec_head: "Rekomendasi Operasional",
      rec_hint: "Panduan mitigasi otomatis",
      rec_empty: "Belum ada rekomendasi.",
      err_conn: "Koneksi gagal:",
      batch_title: "Pemindai Pesanan Massal (CSV)",
      batch_lead: "Unggah file CSV berisi banyak pesanan sekaligus (maks 5.000 baris) untuk mendeteksi risiko keterlambatan dan mengunduh hasilnya.",
      batch_dl_sample: "Unduh Contoh CSV (25 Pesanan)",
      batch_choose: "Pilih file CSV pesanan...",
      batch_scan: "Pindai CSV",
      batch_quick: "Uji Cepat Pakai Contoh CSV",
      batch_err_nofile: "Pilih file CSV terlebih dahulu, atau klik Uji Cepat Pakai Contoh CSV.",
      batch_err_fail: "Gagal memproses CSV:",
      bkpi_total: "Total Pesanan",
      bkpi_late: "Prediksi Telat",
      bkpi_high: "Risiko Tinggi (≥70%)",
      bkpi_avg: "Rata-rata Risiko",
      bchart_split: "Proporsi Hasil Pemindaian",
      bchart_mode: "Prediksi Keterlambatan per Moda",
      bchart_mode_hint: "% Risiko Telat",
      btbl_head: "Tabel Hasil Prediksi (Maks 100 baris pratinjau)",
      btbl_export: "Ekspor Hasil CSV",
      col_mode: "Moda Pengiriman",
      col_market: "Pasar",
      col_country: "Negara",
      col_cat: "Kategori",
      col_sched: "Jadwal (Hari)",
      col_sales: "Penjualan ($)",
      col_prob: "Peluang Telat",
      col_pred: "Prediksi",
      col_tier: "Tingkat",
      col_test_orders: "Jumlah Uji",
      col_actual_late: "Aktual Telat",
      col_acc: "Akurasi",
      col_config: "Konfigurasi",
      col_time: "Waktu",
      an_title: "Evaluasi & Perbandingan Model",
      an_lead: "Evaluasi resmi pada <strong>27.078 pesanan uji</strong> (split stratifikasi 15%) setelah membuang ketat 4 kolom <em>data leakage</em> pasca-pengiriman.",
      an_cmp_head: "Perbandingan Metrik Test Set",
      an_shap_head: "Global SHAP — 10 Fitur Terpenting",
      an_shap_hint: "Rata-rata |SHAP| pada 2.000 sampel uji",
      an_mode_head: "Performa Ensemble per Moda Pengiriman",
      an_mode_hint: "Analisis Error pada Test Set",
      an_tune_head: "Log Hyperparameter Tuning (Validation Set)",
      an_tune_hint: "Percobaan validasi sebelum pemilihan model",
      an_plots_head: "Visualisasi Evaluasi Lengkap",
      an_plots_hint: "Grafik resolusi tinggi tersimpan di assets/",
      cap_roc: "Kurva ROC & Precision-Recall (Tabular ResNet vs CatBoost vs Ensemble)",
      cap_cm: "Confusion Matrix pada 27.078 Pesanan Uji",
      cap_lc: "Tabular ResNet — Kurva Loss, Akurasi & AUC (Train vs Val)",
      cap_eda: "EDA: Tingkat Keterlambatan Historis per Moda Pengiriman & Pasar",
      chart_late: "Berisiko Telat",
      chart_ontime: "Tepat Waktu",
      chart_late_rate: "Tingkat Telat",
      kpi_params: "parameter",
      kpi_trees: "Konvergen di",
      kpi_trees_unit: "pohon",
      shap_map: {
        "Shipping Mode": "Moda Pengiriman",
        Type: "Pembayaran",
        "Days for shipment (scheduled)": "Jadwal Kirim",
        order_hour: "Jam Pesan",
        is_rush_shipment: "SLA Kilat (≤1h)",
        mode_market: "Moda × Pasar",
      },
    },
  };

  const t = (key) => I18N[currentLang]?.[key] ?? I18N.en[key] ?? key;

  const MODE_SCHED_MAP = {
    "Same Day": 0,
    "First Class": 1,
    "Second Class": 2,
    "Standard Class": 4,
  };

  const PRESETS = {
    high: {
      "Shipping Mode": "First Class",
      "Days for shipment (scheduled)": 1,
      Market: "Europe",
      "Order Region": "Western Europe",
      "Order Country": "Francia",
      Type: "DEBIT",
      "Customer Segment": "Consumer",
      "Customer Country": "EE. UU.",
      "Department Name": "Fan Shop",
      "Category Name": "Cleats",
      "Order Item Quantity": 3,
      "Order Item Product Price": 129.99,
      "Order Item Discount Rate": 0.05,
      "Order Item Profit Ratio": 0.18,
      order_hour: 19,
      order_dayofweek: 4,
      order_month: 11,
    },
    medium: {
      "Shipping Mode": "Second Class",
      "Days for shipment (scheduled)": 2,
      Market: "LATAM",
      "Order Region": "Central America",
      "Order Country": "México",
      Type: "DEBIT",
      "Customer Segment": "Corporate",
      "Customer Country": "EE. UU.",
      "Department Name": "Apparel",
      "Category Name": "Men's Footwear",
      "Order Item Quantity": 2,
      "Order Item Product Price": 129.99,
      "Order Item Discount Rate": 0.10,
      "Order Item Profit Ratio": 0.25,
      order_hour: 14,
      order_dayofweek: 2,
      order_month: 7,
    },
    low: {
      "Shipping Mode": "Standard Class",
      "Days for shipment (scheduled)": 4,
      Market: "Pacific Asia",
      "Order Region": "Southeast Asia",
      "Order Country": "Indonesia",
      Type: "CASH",
      "Customer Segment": "Home Office",
      "Customer Country": "Puerto Rico",
      "Department Name": "Golf",
      "Category Name": "Women's Apparel",
      "Order Item Quantity": 1,
      "Order Item Product Price": 50.0,
      "Order Item Discount Rate": 0.02,
      "Order Item Profit Ratio": 0.32,
      order_hour: 9,
      order_dayofweek: 1,
      order_month: 3,
    },
  };

  const fmtPct = (v) => (v == null ? "--%" : `${(Number(v) * 100).toFixed(2)}%`);

  function destroyChart(id) {
    if (charts[id]) {
      charts[id].destroy();
      delete charts[id];
    }
  }

  function getPalette() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    return {
      isDark,
      text: isDark ? "#c8b9d6" : "#4b3c58",
      muted: isDark ? "#8d7c9e" : "#7b6c88",
      grid: isDark ? "rgba(255, 255, 255, 0.07)" : "rgba(45, 24, 62, 0.07)",
      plum: isDark ? "#e0488e" : "#a61b5c",
      plumSoft: isDark ? "rgba(224, 72, 142, 0.26)" : "rgba(166, 27, 92, 0.20)",
      plumMid: isDark ? "#c83b7f" : "#c2256b",
      violet: isDark ? "#a78bfa" : "#7c3aed",
      emerald: isDark ? "#2cc490" : "#129a6f",
      amber: isDark ? "#f5b041" : "#d97706",
    };
  }

  // ==================== LANGUAGE & THEME SWITCHERS ====================
  function syncThemeButton() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    $("#theme-toggle-label").text(isDark ? t("theme_light") : t("theme_dark"));
  }

  function updateTopbarTitle() {
    const keyMap = {
      overview: "nav_overview",
      analytics: "nav_analytics",
      predict: "nav_predict",
      batch: "nav_batch",
    };
    $("#topbar-title").text(t(keyMap[currentTab] || "nav_overview"));
  }

  function applyLanguage(lang, refreshLive = false) {
    currentLang = lang === "id" ? "id" : "en";
    localStorage.setItem("shipguard-lang", currentLang);
    document.documentElement.setAttribute("lang", currentLang);
    $("#lang-toggle-label").text(currentLang.toUpperCase());

    $("[data-i18n]").each(function () {
      const k = $(this).data("i18n");
      if (k === "batch_choose" && document.getElementById("batch-file-input")?.files?.[0]) {
        return;
      }
      $(this).text(t(k));
    });

    $("[data-i18n-html]").each(function () {
      const k = $(this).data("i18n-html");
      $(this).html(t(k));
    });

    syncThemeButton();
    updateTopbarTitle();
    renderOverviewStatic();
    renderAnalyticsStatic();
    renderOverviewCharts();
    renderAnalyticsCharts();
    if (lastBatchData) renderBatchCharts(lastBatchData);

    if (refreshLive) {
      if (hasSingleResult) {
        $("#single-form").trigger("submit");
      }
      if (lastBatchData && lastBatchWasSample !== null) {
        runBatchScan(lastBatchWasSample);
      }
    }
  }

  $("#btn-lang-toggle").on("click", function () {
    applyLanguage(currentLang === "en" ? "id" : "en", true);
  });

  $("#btn-theme-toggle").on("click", function () {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("shipguard-theme", next);
    syncThemeButton();
    renderOverviewCharts();
    renderAnalyticsCharts();
    if (lastBatchData) renderBatchCharts(lastBatchData);
  });

  // ==================== NAVIGATION & SIDEBAR ====================
  function switchTab(tabId) {
    const $btn = $(`.nav-link[data-tab="${tabId}"]`);
    if (!$btn.length) return;
    currentTab = tabId;
    $(".nav-link").removeClass("active");
    $btn.addClass("active");
    $(".panel").removeClass("active");
    $(`#tab-${tabId}`).addClass("active");
    updateTopbarTitle();
    $("#app-shell").removeClass("mobile-open");
    if (tabId === "overview") renderOverviewCharts();
    if (tabId === "analytics") renderAnalyticsCharts();
    if (tabId === "batch" && lastBatchData) renderBatchCharts(lastBatchData);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  $(".nav-link").on("click", function () {
    switchTab($(this).data("tab"));
  });

  $("[data-jump]").on("click", function () {
    switchTab($(this).data("jump"));
  });

  $("#btn-toggle-sidebar").on("click", function () {
    if (window.innerWidth <= 860) {
      $("#app-shell").toggleClass("mobile-open");
    } else {
      $("#app-shell").toggleClass("sidebar-collapsed");
    }
  });

  $("#sidebar-backdrop").on("click", function () {
    $("#app-shell").removeClass("mobile-open");
  });

  // ==================== OVERVIEW PAGE ====================
  function renderOverviewStatic() {
    const m = metricsData.models || {};
    const mRes = m.tabular_resnet?.test_metrics || {};
    const mCb = m.catboost?.test_metrics || {};
    const mEns = m.ensemble?.test_metrics || {};
    const byMode = metricsData.error_analysis_by_shipping_mode || {};
    const rawModes = metricsData.dataset?.late_rate_by_shipping_mode || {};

    $("#sb-acc-resnet").text(fmtPct(mRes.accuracy));
    $("#sb-acc-cb").text(fmtPct(mCb.accuracy));
    $("#sb-acc-ens").text(fmtPct(mEns.accuracy));

    if (mEns.roc_auc) $("#ov-auc").text(mEns.roc_auc.toFixed(4));
    if (mEns.pr_auc) $("#ov-prauc").text(`PR-AUC ${mEns.pr_auc.toFixed(4)}`);
    if (mEns.accuracy) {
      $("#ov-acc").text(fmtPct(mEns.accuracy));
      const circumference = 2 * Math.PI * 54;
      const offset = circumference * (1 - mEns.accuracy);
      $("#ov-ring-arc").css("stroke-dashoffset", offset.toFixed(1));
    }
    if (byMode["Same Day"]) $("#ov-sameday").text(fmtPct(byMode["Same Day"].accuracy));
    if (byMode["First Class"]) $("#ov-firstclass").text(fmtPct(byMode["First Class"].accuracy));
    if (rawModes["First Class"]) $("#ov-peak-mode").text(fmtPct(rawModes["First Class"]));
    if (mEns.f1_score) $("#ov-f1").text(fmtPct(mEns.f1_score));

    $("#ov-foot-res").text(fmtPct(mRes.accuracy));
    $("#ov-foot-cb").text(fmtPct(mCb.accuracy));
    $("#ov-foot-ens").text(fmtPct(mEns.accuracy));

    const shapTop5 = (metricsData.global_shap_top12 || []).slice(0, 5);
    if (shapTop5.length) {
      const maxVal = shapTop5[0].mean_abs_shap || 1;
      const barColors = ["#a61b5c", "#c2256b", "#9b4dca", "#7c3aed", "#d9488b"];
      const shapMap = I18N[currentLang].shap_map || {};
      const html = shapTop5
        .map((item, idx) => {
          const pct = Math.max(8, (item.mean_abs_shap / maxVal) * 100);
          const label = shapMap[item.feature] || item.feature;
          return `
            <div class="funnel-row">
              <div class="funnel-meta">
                <span>${label}</span>
                <strong>${item.mean_abs_shap.toFixed(3)}</strong>
              </div>
              <div class="funnel-track">
                <div class="funnel-bar" style="width:${pct.toFixed(1)}%; background:${barColors[idx % barColors.length]};"></div>
              </div>
            </div>`;
        })
        .join("");
      $("#ov-shap-funnel").html(html);
    }
  }

  function renderOverviewCharts() {
    const p = getPalette();
    const m = metricsData.models || {};
    const hist = m.tabular_resnet?.history || {};
    const valAuc = hist.val_auc || [];
    const trainAcc = hist.train_acc || [];
    const valAcc = hist.val_acc || [];
    const rawModes = metricsData.dataset?.late_rate_by_shipping_mode || {};

    const ctxArea = document.getElementById("ovAreaChart");
    if (ctxArea && valAuc.length) {
      destroyChart("ovAreaChart");
      const gCtx = ctxArea.getContext("2d");
      const grad = gCtx.createLinearGradient(0, 0, 0, 190);
      grad.addColorStop(0, p.plumSoft);
      grad.addColorStop(1, "rgba(166, 27, 92, 0.0)");

      charts.ovAreaChart = new Chart(gCtx, {
        type: "line",
        data: {
          labels: valAuc.map((_, i) => `Ep ${i + 1}`),
          datasets: [
            {
              label: "Tabular ResNet Val ROC-AUC",
              data: valAuc,
              borderColor: p.plum,
              backgroundColor: grad,
              fill: true,
              tension: 0.38,
              borderWidth: 2.5,
              pointRadius: 0,
              pointHoverRadius: 5,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: { label: (ctx) => `Val ROC-AUC: ${ctx.parsed.y.toFixed(4)}` },
            },
          },
          scales: {
            x: {
              grid: { display: false },
              ticks: { color: p.muted, maxTicksLimit: 9, font: { size: 11 } },
            },
            y: {
              min: 0.755,
              max: 0.79,
              grid: { color: p.grid },
              ticks: { color: p.muted, font: { size: 11 }, callback: (v) => v.toFixed(3) },
            },
          },
        },
      });
    }

    const ctxMode = document.getElementById("ovModeBarChart");
    if (ctxMode && Object.keys(rawModes).length) {
      destroyChart("ovModeBarChart");
      const ordered = ["First Class", "Second Class", "Same Day", "Standard Class"].filter((k) => rawModes[k] != null);
      const shortLabels = ordered.map((k) => k.replace(" Class", ""));
      const vals = ordered.map((k) => Number((rawModes[k] * 100).toFixed(1)));

      charts.ovModeBarChart = new Chart(ctxMode.getContext("2d"), {
        type: "bar",
        data: {
          labels: shortLabels,
          datasets: [
            {
              data: vals,
              backgroundColor: [p.plum, p.plumMid, p.violet, p.emerald],
              borderRadius: 7,
              maxBarThickness: 34,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: { callbacks: { label: (ctx) => `${t("chart_late_rate")}: ${ctx.parsed.y}%` } },
          },
          scales: {
            x: { grid: { display: false }, ticks: { color: p.text, font: { size: 11 } } },
            y: {
              min: 0,
              max: 100,
              grid: { color: p.grid },
              ticks: { color: p.muted, font: { size: 11 }, callback: (v) => `${v}%` },
            },
          },
        },
      });
    }

    const ctxConv = document.getElementById("ovConvChart");
    if (ctxConv && trainAcc.length) {
      destroyChart("ovConvChart");
      charts.ovConvChart = new Chart(ctxConv.getContext("2d"), {
        type: "line",
        data: {
          labels: trainAcc.map((_, i) => `E${i + 1}`),
          datasets: [
            {
              label: "Train Acc",
              data: trainAcc.map((v) => +(v * 100).toFixed(2)),
              borderColor: p.plum,
              tension: 0.35,
              borderWidth: 2,
              pointRadius: 0,
            },
            {
              label: "Val Acc",
              data: valAcc.map((v) => +(v * 100).toFixed(2)),
              borderColor: p.violet,
              borderDash: [4, 4],
              tension: 0.35,
              borderWidth: 2,
              pointRadius: 0,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: {
              position: "top",
              align: "start",
              labels: { color: p.muted, boxWidth: 10, font: { size: 11 } },
            },
          },
          scales: {
            x: { grid: { display: false }, ticks: { color: p.muted, maxTicksLimit: 6, font: { size: 10.5 } } },
            y: {
              min: 69,
              max: 74,
              grid: { color: p.grid },
              ticks: { color: p.muted, font: { size: 10.5 }, callback: (v) => `${v}%` },
            },
          },
        },
      });
    }
  }

  // ==================== SINGLE PREDICTION & LIVE SHAP ====================
  function recalcOrderTotals() {
    const qty = Number($("#inp-qty").val() || 1);
    const price = Number($("#inp-price").val() || 0);
    const disc = Number($("#inp-disc").val() || 0);
    const sales = qty * price;
    const total = sales * (1 - disc);
    $("#inp-sales").val(sales.toFixed(2));
    $("#inp-total").val(total.toFixed(2));
  }

  $("#inp-mode").on("change", function () {
    const mode = $(this).val();
    if (MODE_SCHED_MAP[mode] !== undefined) {
      $("#inp-sched").val(MODE_SCHED_MAP[mode]);
    }
  });

  $("#inp-qty, #inp-price, #inp-disc").on("input", recalcOrderTotals);

  $("[data-preset]").on("click", function () {
    const preset = PRESETS[$(this).data("preset")];
    if (!preset) return;
    const form = document.getElementById("single-form");
    Object.entries(preset).forEach(([k, v]) => {
      const field = form.elements.namedItem(k);
      if (field) field.value = v;
    });
    recalcOrderTotals();
    $("#single-form").trigger("submit");
  });

  $("#single-form").on("submit", async function (e) {
    e.preventDefault();
    recalcOrderTotals();
    const $btn = $("#btn-predict-single");
    const $verdict = $("#single-verdict");
    const $strip = $("#single-model-strip");
    const $shapBox = $("#shap-container");
    const $recList = $("#rec-list");
    const $lat = $("#single-latency");

    const payload = { lang: currentLang };
    new FormData(this).forEach((v, k) => {
      payload[k] = v;
    });

    $btn.prop("disabled", true).text(t("btn_analyzing"));
    try {
      const res = await fetch("/api/predict/single", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!data.ok) {
        $verdict.html(`<span class="error-text">${data.error}</span>`);
        return;
      }

      hasSingleResult = true;
      const r = data.result;
      const cls = r.risk_key === "high" ? "txt-plum" : r.risk_key === "medium" ? "txt-amber" : "txt-emerald";
      $lat.text(`${r.latency_ms} ms • ${t("res_threshold")} ${(r.threshold * 100).toFixed(1)}%`);

      $verdict.html(`
        <div>
          <div class="v-kicker">${r.active_model}</div>
          <div class="v-title ${cls}">${r.prediction}</div>
          <span class="tier-pill tier-${r.risk_key}">${r.risk_tier}</span>
        </div>
        <div class="v-right">
          <div class="v-kicker">${t("res_prob_label")}</div>
          <div class="v-pct ${cls}">${fmtPct(r.delay_probability)}</div>
        </div>`);

      const mc = r.model_comparison;
      $strip.removeClass("hidden").html(`
        <div class="mini-m"><span>Tabular ResNet</span><strong>${fmtPct(mc.tabular_resnet)}</strong></div>
        <div class="mini-m"><span>CatBoost Tuned</span><strong>${fmtPct(mc.catboost)}</strong></div>
        <div class="mini-m"><span>Blended Ensemble</span><strong class="${cls}">${fmtPct(mc.ensemble)}</strong></div>`);

      const feats = r.shap.top_features || [];
      const maxAbs = Math.max(...feats.map((f) => Math.abs(f.shap_value)), 0.05);
      $shapBox.html(
        feats
          .map((f) => {
            const pct = Math.min(48, Math.max(4, (Math.abs(f.shap_value) / maxAbs) * 48));
            const isLate = f.shap_value >= 0;
            const barStyle = isLate ? `left:50%;width:${pct.toFixed(1)}%` : `right:50%;width:${pct.toFixed(1)}%`;
            const sign = isLate ? "+" : "";
            return `
              <div class="shap-row">
                <div>
                  <div class="shap-feat" title="${f.label}">${f.label}</div>
                  <div class="shap-val-sub" title="${f.value}">${f.value}</div>
                </div>
                <div class="shap-track">
                  <div class="shap-mid"></div>
                  <div class="shap-bar ${isLate ? "late" : "ontime"}" style="${barStyle}"></div>
                </div>
                <div class="shap-num ${isLate ? "txt-plum" : "txt-emerald"}">${sign}${f.shap_value.toFixed(3)}</div>
              </div>`;
          })
          .join("")
      );

      $recList.html((r.recommendations || []).map((txt) => `<li>${txt}</li>`).join(""));
    } catch (err) {
      $verdict.html(`<span class="error-text">${t("err_conn")} ${err.message}</span>`);
    } finally {
      $btn.prop("disabled", false).text(t("btn_predict"));
    }
  });

  // ==================== BATCH CSV SCANNER ====================
  $("#batch-file-input").on("change", function () {
    const f = this.files?.[0];
    $("#batch-file-label").text(f ? f.name : t("batch_choose"));
  });

  function renderBatchCharts(r) {
    const p = getPalette();

    destroyChart("batchSplitChart");
    charts.batchSplitChart = new Chart(document.getElementById("batchSplitChart").getContext("2d"), {
      type: "doughnut",
      data: {
        labels: [t("chart_late"), t("chart_ontime")],
        datasets: [{ data: [r.late_count, r.ontime_count], backgroundColor: [p.plum, p.emerald], borderWidth: 0, cutout: "66%" }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { color: p.text } } },
      },
    });

    destroyChart("batchModeChart");
    const mLabels = Object.keys(r.late_rate_by_mode || {});
    const mVals = mLabels.map((k) => r.late_rate_by_mode[k]);
    charts.batchModeChart = new Chart(document.getElementById("batchModeChart").getContext("2d"), {
      type: "bar",
      data: {
        labels: mLabels,
        datasets: [{ data: mVals, backgroundColor: p.violet, borderRadius: 7, maxBarThickness: 38 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { color: p.text } },
          y: { min: 0, max: 100, grid: { color: p.grid }, ticks: { color: p.muted, callback: (v) => `${v}%` } },
        },
      },
    });
  }

  async function runBatchScan(useSample) {
    const $err = $("#batch-error").addClass("hidden");
    const modelChoice = $("#batch-model-choice").val();

    const fd = new FormData();
    fd.append("model_choice", modelChoice);
    fd.append("lang", currentLang);
    if (useSample) {
      fd.append("use_sample", "true");
    } else {
      const f = document.getElementById("batch-file-input").files?.[0];
      if (!f) {
        $err.text(t("batch_err_nofile")).removeClass("hidden");
        return;
      }
      fd.append("file", f);
    }

    try {
      const res = await fetch("/api/predict/batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!data.ok) {
        $err.text(data.error).removeClass("hidden");
        return;
      }
      const r = data.result;
      lastBatchData = r;
      lastBatchWasSample = useSample;
      lastBatchCsv = r.csv_download || "";
      $("#batch-results").removeClass("hidden");

      $("#b-total").text(r.total_orders.toLocaleString());
      $("#b-late").text(`${r.late_count} (${r.late_rate_pct}%)`);
      $("#b-high").text(r.high_risk_count.toLocaleString());
      $("#b-avg").text(`${r.avg_delay_prob_pct}%`);
      $("#b-latency").text(`${r.latency_ms} ms`);

      renderBatchCharts(r);

      $("#batch-table tbody").html(
        (r.rows || [])
          .map((row) => {
            const isLate = Number(row._is_late) === 1;
            const tierKey = row._tier_key || "low";
            return `
              <tr>
                <td>${row["Shipping Mode"]}</td>
                <td>${row["Market"]}</td>
                <td>${row["Order Country"]}</td>
                <td>${row["Category"]}</td>
                <td class="mono">${row["Scheduled Days"]}</td>
                <td class="mono">$${Number(row["Sales ($)"]).toFixed(2)}</td>
                <td class="mono"><strong>${row["Delay Prob (%)"]}%</strong></td>
                <td class="${isLate ? "txt-plum" : "txt-emerald"}"><strong>${row["Prediction"]}</strong></td>
                <td><span class="tier-pill tier-${tierKey}">${row["Risk Tier"]}</span></td>
              </tr>`;
          })
          .join("")
      );
    } catch (err) {
      $err.text(`${t("batch_err_fail")} ${err.message}`).removeClass("hidden");
    }
  }

  $("#btn-run-batch").on("click", () => runBatchScan(false));
  $("#btn-run-sample-batch").on("click", () => runBatchScan(true));
  $("#btn-download-batch").on("click", () => {
    if (!lastBatchCsv) return;
    const blob = new Blob([lastBatchCsv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "shipguard_batch_predictions.csv";
    a.click();
  });

  // ==================== MODEL ANALYTICS ====================
  function renderAnalyticsStatic() {
    const m = metricsData.models || {};
    const mRes = m.tabular_resnet?.test_metrics || {};
    const mCb = m.catboost?.test_metrics || {};
    const mEns = m.ensemble?.test_metrics || {};

    const cards = [
      {
        title: "Tabular ResNet (PyTorch)",
        acc: mRes.accuracy,
        f1: mRes.f1_score,
        auc: mRes.roc_auc,
        extra: `${(m.tabular_resnet?.params || 0).toLocaleString()} ${t("kpi_params")}`,
      },
      {
        title: "CatBoost Classifier (Tuned)",
        acc: mCb.accuracy,
        f1: mCb.f1_score,
        auc: mCb.roc_auc,
        extra: `${t("kpi_trees")} ${m.catboost?.best_iteration || "-"} ${t("kpi_trees_unit")}`,
      },
      {
        title: "Weighted Ensemble",
        acc: mEns.accuracy,
        f1: mEns.f1_score,
        auc: mEns.roc_auc,
        extra: `${Math.round((m.ensemble?.weight_catboost || 0) * 100)}% CB + ${Math.round((m.ensemble?.weight_resnet || 0) * 100)}% ResNet (τ=${m.ensemble?.optimal_threshold || 0.41})`,
      },
    ];

    $("#analytics-kpi-cards").html(
      cards
        .map(
          (c) => `
          <div class="card kpi-tile">
            <span class="eyebrow">${c.title}</span>
            <strong class="kpi-num txt-plum">${fmtPct(c.acc)}</strong>
            <div class="kpi-sub">F1: <strong>${fmtPct(c.f1)}</strong> • ROC-AUC: <strong>${c.auc ? c.auc.toFixed(4) : "--"}</strong></div>
            <div class="kpi-sub">${c.extra}</div>
          </div>`
        )
        .join("")
    );

    const byMode = metricsData.error_analysis_by_shipping_mode || {};
    $("#mode-analysis-table tbody").html(
      Object.entries(byMode)
        .map(
          ([mode, info]) => `
          <tr>
            <td><strong>${mode}</strong></td>
            <td class="mono">${info.count.toLocaleString()}</td>
            <td class="mono">${fmtPct(info.actual_late_rate)}</td>
            <td class="mono">${fmtPct(info.accuracy)}</td>
            <td class="mono">${fmtPct(info.f1_score)}</td>
          </tr>`
        )
        .join("")
    );

    const allTrials = [
      ...(m.tabular_resnet?.tuning_trials || []),
      ...(m.catboost?.tuning_trials || []),
    ];
    $("#tuning-table tbody").html(
      allTrials
        .map(
          (tRow) => `
          <tr>
            <td>${tRow.config}</td>
            <td class="mono">${fmtPct(tRow.val_accuracy)}</td>
            <td class="mono">${fmtPct(tRow.val_f1)}</td>
            <td class="mono"><strong>${tRow.val_auc.toFixed(4)}</strong></td>
            <td class="mono">${tRow.train_seconds}s</td>
          </tr>`
        )
        .join("")
    );
  }

  function renderAnalyticsCharts() {
    const p = getPalette();
    const m = metricsData.models || {};
    const mRes = m.tabular_resnet?.test_metrics || {};
    const mCb = m.catboost?.test_metrics || {};
    const mEns = m.ensemble?.test_metrics || {};

    const ctxCmp = document.getElementById("analyticsCompareChart");
    if (ctxCmp && mRes.accuracy) {
      destroyChart("analyticsCompareChart");
      charts.analyticsCompareChart = new Chart(ctxCmp.getContext("2d"), {
        type: "bar",
        data: {
          labels: ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
          datasets: [
            {
              label: "Tabular ResNet",
              data: [mRes.accuracy, mRes.precision, mRes.recall, mRes.f1_score, mRes.roc_auc].map((x) => +(x * 100).toFixed(2)),
              backgroundColor: p.violet,
              borderRadius: 6,
            },
            {
              label: "CatBoost Tuned",
              data: [mCb.accuracy, mCb.precision, mCb.recall, mCb.f1_score, mCb.roc_auc].map((x) => +(x * 100).toFixed(2)),
              backgroundColor: p.plum,
              borderRadius: 6,
            },
            {
              label: "Ensemble",
              data: [mEns.accuracy, mEns.precision, mEns.recall, mEns.f1_score, mEns.roc_auc].map((x) => +(x * 100).toFixed(2)),
              backgroundColor: p.emerald,
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: p.text } } },
          scales: {
            x: { grid: { display: false }, ticks: { color: p.text } },
            y: { min: 50, max: 100, grid: { color: p.grid }, ticks: { color: p.muted, callback: (v) => `${v}%` } },
          },
        },
      });
    }

    const shapTop = (metricsData.global_shap_top12 || []).slice(0, 10);
    const ctxShap = document.getElementById("analyticsShapChart");
    if (ctxShap && shapTop.length) {
      destroyChart("analyticsShapChart");
      charts.analyticsShapChart = new Chart(ctxShap.getContext("2d"), {
        type: "bar",
        data: {
          labels: shapTop.map((s) => s.feature),
          datasets: [{ data: shapTop.map((s) => s.mean_abs_shap), backgroundColor: p.plum, borderRadius: 6, maxBarThickness: 18 }],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { grid: { color: p.grid }, ticks: { color: p.muted } },
            y: { grid: { display: false }, ticks: { color: p.text, font: { size: 11 } } },
          },
        },
      });
    }
  }

  // Initial Render
  applyLanguage(currentLang, false);
});
