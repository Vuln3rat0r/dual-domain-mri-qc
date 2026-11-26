/**
 * Astryx Clinical PACS Console - Schema-Driven Interactive Controller
 * Real-time dual-domain inference, interactive cine scrubbing, W/L filter,
 * Grad-CAM attribution, authentic pixel sampling, and two-model gating.
 */

(function () {
    'use strict';

    // Application State
    const state = {
        config: null,
        currentModel: 'dual_domain', // 'dual_domain' or 'spatial_baseline'
        currentExam: 'mr_art_motion',
        currentProfile: 'transient',
        currentSliceIdx: 12,
        currentSeverity: 1,
        operatingMode: 'balanced', // 'balanced' or 'high_sensitivity_neuro'
        windowLevel: { brightness: 100, contrast: 100 },
        crosshairEnabled: true,
        camOpacity: 0.85,
        cineTimer: null,
        cineFps: 12,
        isPlayingCine: false,
        sequenceData: null,
        currentSliceData: null,
        allGallerySamples: [],
        isLoading: false
    };

    // DOM Elements Cache
    const el = {};

    // Offscreen Canvas for Authentic Pixel Sampling (No Mock Formulas)
    const pixelCanvas = document.createElement('canvas');
    pixelCanvas.width = 256;
    pixelCanvas.height = 256;
    const pixelCtx = pixelCanvas.getContext('2d', { willReadFrequently: true });

    function initElements() {
        el.examSelect = document.getElementById('exam-select');
        el.volProfileTag = document.getElementById('vol-profile-tag');
        el.actionBadgeBox = document.getElementById('action-badge-box');
        el.triageActionText = document.getElementById('triage-action-text');
        el.triageSubtext = document.getElementById('triage-subtext');

        el.valSubjectName = document.getElementById('val-subject-name');
        el.valSliceCount = document.getElementById('val-slice-count');
        el.valMeanQ = document.getElementById('val-mean-q');
        el.valFCorrupt = document.getElementById('val-f-corrupt');
        el.valRunLen = document.getElementById('val-run-len');
        el.valRuleTrigger = document.getElementById('val-rule-trigger');
        el.sliceStrip = document.getElementById('slice-strip');

        el.sliceIndexLabel = document.getElementById('slice-index-label');
        el.scrubVal = document.getElementById('scrub-val');
        el.sliceSlider = document.getElementById('slice-slider');

        el.viewSpatial = document.getElementById('view-spatial');
        el.viewFourier = document.getElementById('view-fourier');
        el.viewCam = document.getElementById('view-cam');
        el.viewSpatialWrap = document.getElementById('view-spatial-wrap');
        el.crosshairH = document.getElementById('crosshair-h');
        el.crosshairV = document.getElementById('crosshair-v');
        el.spatialHud = document.getElementById('spatial-hud');

        el.sliderBrightness = document.getElementById('slider-brightness');
        el.sliderContrast = document.getElementById('slider-contrast');
        el.valBrightness = document.getElementById('val-brightness');
        el.valContrast = document.getElementById('val-contrast');

        el.gaugeProgress = document.getElementById('gauge-progress');
        el.gaugeScoreVal = document.getElementById('gauge-score-val');
        el.gaugeThresholdDelta = document.getElementById('gauge-threshold-delta');
        el.badgeOperatingMode = document.getElementById('badge-operating-mode');
        el.badgeModelName = document.getElementById('badge-model-name');
        el.badgeLatencyVal = document.getElementById('badge-latency-val');
        el.badgeEngineType = document.getElementById('badge-engine-type');
        el.headerStreamTag = document.getElementById('header-stream-tag');
        el.modelDetailsBadge = document.getElementById('model-details-badge');

        el.repSnr = document.getElementById('rep-snr');
        el.repQi1 = document.getElementById('rep-qi1');
        el.repDispersion = document.getElementById('rep-dispersion');
        el.repDominantAxis = document.getElementById('rep-dominant-axis');
        el.repAlphaGate = document.getElementById('rep-alpha-gate');
        el.alphaSpatialBar = document.getElementById('alpha-spatial-bar');
        el.alphaSpectralBar = document.getElementById('alpha-spectral-bar');
        el.repPCaution = document.getElementById('rep-p-caution');
        el.repPRepeat = document.getElementById('rep-p-repeat');

        el.radiologyReportBox = document.getElementById('radiology-report-box');
        el.galleryContainer = document.getElementById('gallery-container');
        el.astryxToast = document.getElementById('astryx-toast');
        el.toastMsg = document.getElementById('toast-msg');
        el.btnPlayCine = document.getElementById('btn-play-cine');

        // Dynamic Containers
        el.modelSelectorGroup = document.getElementById('model-selector-group');
        el.profileButtonsGroup = document.getElementById('profile-buttons-group');
        el.severityButtonsGroup = document.getElementById('severity-buttons-group');
        el.operatingModeGroup = document.getElementById('operating-mode-group');
        el.wlPresetsContainer = document.getElementById('wl-presets-container');
        el.keyboardHudContainer = document.getElementById('keyboard-hud-container');

        // Bind image load for genuine pixel sampling
        if (el.viewSpatial) {
            el.viewSpatial.addEventListener('load', () => {
                try {
                    pixelCtx.clearRect(0, 0, 256, 256);
                    pixelCtx.drawImage(el.viewSpatial, 0, 0, 256, 256);
                } catch (e) {
                    console.warn('Canvas pixel buffering notice:', e);
                }
            });
        }
    }

    // Dynamic Schema Initializer
    async function loadConfigurationSchema() {
        try {
            const res = await fetch('/api/config');
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            state.config = await res.json();

            // Populate all UI components dynamically from schema
            renderModelButtons(state.config.models);
            renderCohortSelect(state.config.cohorts);
            renderProfileButtons(state.config.motion_profiles);
            renderSeverityButtons(state.config.severity_levels);
            renderOperatingModeButtons(state.config.operating_modes);
            renderWlPresets(state.config.wl_presets);
            renderKeyboardHud(state.config.keyboard_shortcuts);

            // Set initial model info
            updateModelHeaderInfo();

            // Trigger primary sequence fetch
            await loadSequence();
        } catch (err) {
            console.error('Failed to load configuration schema:', err);
            showToast('⚠️ Error loading configuration schema: ' + err.message);
        }
    }

    // Dynamic UI Component Builders
    function renderModelButtons(models) {
        if (!el.modelSelectorGroup || !models) return;
        el.modelSelectorGroup.innerHTML = '';

        models.forEach(m => {
            const btn = document.createElement('button');
            const isSelected = m.id === state.currentModel;
            btn.className = 'astryx-segmented-control-item' + (isSelected ? ' active' : '');
            btn.id = `btn-model-${m.id}`;
            btn.setAttribute('data-selected', isSelected ? 'true' : 'false');
            btn.innerText = m.name;
            btn.onclick = () => switchModel(m.id);
            el.modelSelectorGroup.appendChild(btn);
        });
    }

    function renderCohortSelect(cohorts) {
        if (!el.examSelect || !cohorts) return;
        el.examSelect.innerHTML = '';

        // Group cohorts by category
        const groups = {};
        cohorts.forEach(c => {
            if (!groups[c.group]) groups[c.group] = [];
            groups[c.group].push(c);
        });

        for (const [groupName, groupCohorts] of Object.entries(groups)) {
            const optgroup = document.createElement('optgroup');
            optgroup.label = groupName;
            groupCohorts.forEach(c => {
                const opt = document.createElement('option');
                opt.value = c.id;
                opt.innerText = `${c.name} (${c.slice_count} slices)`;
                if (c.id === state.currentExam) opt.selected = true;
                optgroup.appendChild(opt);
            });
            el.examSelect.appendChild(optgroup);
        }
    }

    function renderProfileButtons(profiles) {
        if (!el.profileButtonsGroup || !profiles) return;
        el.profileButtonsGroup.innerHTML = '';

        profiles.forEach(p => {
            const btn = document.createElement('button');
            btn.className = 'btn' + (p.id === state.currentProfile ? ' active' : '');
            btn.id = `btn-${p.id}`;
            btn.innerText = p.label;
            btn.onclick = () => switchProfile(p.id);
            el.profileButtonsGroup.appendChild(btn);
        });
    }

    function renderSeverityButtons(severities) {
        if (!el.severityButtonsGroup || !severities) return;
        el.severityButtonsGroup.innerHTML = '';

        severities.forEach(s => {
            const btn = document.createElement('button');
            btn.className = 'btn' + (s.id === state.currentSeverity ? ' active' : '');
            btn.id = `sev-${s.id}`;
            btn.innerText = s.label;
            btn.onclick = () => switchSeverity(s.id);
            el.severityButtonsGroup.appendChild(btn);
        });
    }

    function renderOperatingModeButtons(modes) {
        if (!el.operatingModeGroup || !modes) return;
        el.operatingModeGroup.innerHTML = '';

        modes.forEach(m => {
            const btn = document.createElement('button');
            btn.className = 'btn' + (m.id === state.operatingMode ? ' active' : '');
            btn.id = `btn-mode-${m.id}`;
            btn.innerText = m.label;
            btn.onclick = () => switchOperatingMode(m.id);
            el.operatingModeGroup.appendChild(btn);
        });
    }

    function renderWlPresets(presets) {
        if (!el.wlPresetsContainer || !presets) return;
        el.wlPresetsContainer.innerHTML = '<span style="font-size:10px; color:var(--color-text-secondary); margin-right:4px;">Presets:</span>';

        presets.forEach(p => {
            const btn = document.createElement('button');
            btn.className = 'btn-mini';
            btn.innerText = p.label;
            btn.onclick = () => setWindowLevelPreset(p.id);
            el.wlPresetsContainer.appendChild(btn);
        });
    }

    function renderKeyboardHud(shortcuts) {
        if (!el.keyboardHudContainer || !shortcuts) return;
        el.keyboardHudContainer.innerHTML = '';

        shortcuts.forEach(s => {
            const item = document.createElement('div');
            item.className = 'kbd-pill';
            item.innerHTML = `<kbd>${s.key}</kbd> ${s.action}`;
            el.keyboardHudContainer.appendChild(item);
        });
    }

    function updateModelHeaderInfo() {
        if (!state.config || !state.config.models) return;
        const currentModelObj = state.config.models.find(m => m.id === state.currentModel) || state.config.models[0];

        if (el.badgeModelName) el.badgeModelName.innerText = currentModelObj.name.split(' (')[0];
        if (el.badgeLatencyVal) el.badgeLatencyVal.innerText = `${currentModelObj.latency_ms} ms (${currentModelObj.fps} fps)`;
        if (el.badgeEngineType) el.badgeEngineType.innerText = currentModelObj.is_dual_domain ? 'FP16 TENSOR-RT' : 'PYTORCH SPATIAL';
        if (el.headerStreamTag) el.headerStreamTag.innerText = currentModelObj.is_dual_domain ? 'DUAL-STREAM DYNAMIC FUSION' : 'SINGLE-STREAM IMAGE BACKBONE';
        if (el.modelDetailsBadge) el.modelDetailsBadge.innerText = `${currentModelObj.architecture} | Checkpoint: ${currentModelObj.checkpoint}`;
    }

    // Model Switcher
    function switchModel(modelId) {
        if (state.currentModel === modelId) return;
        state.currentModel = modelId;

        // Update button states
        if (el.modelSelectorGroup) {
            Array.from(el.modelSelectorGroup.children).forEach(btn => {
                if (btn.id === `btn-model-${modelId}`) {
                    btn.classList.add('active');
                    btn.setAttribute('data-selected', 'true');
                } else {
                    btn.classList.remove('active');
                    btn.setAttribute('data-selected', 'false');
                }
            });
        }

        updateModelHeaderInfo();
        showToast(`Switched active inference model to: ${modelId === 'dual_domain' ? 'Dual-Domain Motion Gate' : 'Spatial Baseline'}`);
        loadSequence();
    }

    // Sequence Volumetric Analysis
    async function loadSequence() {
        try {
            state.isLoading = true;
            const url = `/analyze?exam_type=${state.currentExam}&motion_profile=${state.currentProfile}&operating_mode=${state.operatingMode}&model_type=${state.currentModel}`;
            const res = await fetch(url);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            state.sequenceData = await res.json();

            // Update Volumetric Summary
            if (el.volProfileTag) el.volProfileTag.innerText = state.currentProfile.toUpperCase();
            if (el.valSubjectName) el.valSubjectName.innerText = state.sequenceData.subject || 'MRI Series';
            if (el.valSliceCount) el.valSliceCount.innerText = `${state.sequenceData.slice_count} slices`;
            if (el.valMeanQ) el.valMeanQ.innerText = state.sequenceData.mean_quality !== undefined ? state.sequenceData.mean_quality.toFixed(3) : '--';
            if (el.valFCorrupt) el.valFCorrupt.innerText = (state.sequenceData.corrupted_fraction * 100).toFixed(1) + '%';
            if (el.valRunLen) el.valRunLen.innerText = `${state.sequenceData.worst_run_length} slices`;
            if (el.valRuleTrigger) el.valRuleTrigger.innerText = state.sequenceData.decision_rule_trigger || 'NOMINAL';

            // Update Triage Action Banner
            updateTriageBanner(state.sequenceData.triage_action, state.sequenceData.decision_rule_trigger);

            // Render Slice Heat-Strip
            renderSliceStrip();

            // Update Slider bounds
            if (el.sliceSlider) {
                el.sliceSlider.max = state.sequenceData.slice_count - 1;
                if (state.currentSliceIdx >= state.sequenceData.slice_count) {
                    state.currentSliceIdx = 0;
                }
                el.sliceSlider.value = state.currentSliceIdx;
            }

            // Load slice detail
            await loadSliceDetail();
        } catch (err) {
            console.error('Error loading sequence analysis:', err);
            showToast('⚠️ Error analyzing sequence: ' + err.message);
        } finally {
            state.isLoading = false;
        }
    }

    function updateTriageBanner(action, trigger) {
        if (!el.actionBadgeBox || !el.triageActionText || !el.triageSubtext) return;

        el.actionBadgeBox.className = 'astryx-banner';
        if (action === 'ACCEPT') {
            el.actionBadgeBox.setAttribute('data-status', 'success');
            el.triageActionText.innerText = 'ACCEPT';
            el.triageSubtext.innerText = 'Pass Directly to Clinical PACS Archive';
        } else if (action === 'CAUTION') {
            el.actionBadgeBox.setAttribute('data-status', 'warning');
            el.triageActionText.innerText = 'CAUTION';
            el.triageSubtext.innerText = 'Flag for Review (Marginal Diagnostics)';
        } else {
            el.actionBadgeBox.setAttribute('data-status', 'error');
            el.triageActionText.innerText = 'REPEAT SLICE';
            el.triageSubtext.innerText = 'Re-Scan Required Before Table Release';
        }
    }

    // Render Slice Strip Micro-Cells
    function renderSliceStrip() {
        if (!el.sliceStrip || !state.sequenceData || !state.sequenceData.slices) return;
        el.sliceStrip.innerHTML = '';

        state.sequenceData.slices.forEach((s, idx) => {
            const cell = document.createElement('div');
            cell.className = 'heatstrip-cell';

            if (s.quality_score >= 0.70) {
                cell.classList.add('cell-pass');
            } else if (s.quality_score >= 0.40) {
                cell.classList.add('cell-warn');
            } else {
                cell.classList.add('cell-fail');
            }

            if (idx === state.currentSliceIdx) {
                cell.classList.add('cell-active');
            }

            cell.title = `Slice #${idx + 1} | Q = ${s.quality_score.toFixed(3)} | Sev: L${s.predicted_severity}`;
            cell.onclick = () => onSelectSlice(idx);
            el.sliceStrip.appendChild(cell);
        });
    }

    function updateActiveStripCell() {
        if (!el.sliceStrip) return;
        const cells = el.sliceStrip.children;
        for (let i = 0; i < cells.length; i++) {
            if (i === state.currentSliceIdx) {
                cells[i].classList.add('cell-active');
            } else {
                cells[i].classList.remove('cell-active');
            }
        }
    }

    // Slice Detail Inspection
    async function loadSliceDetail() {
        try {
            const totalSlices = state.sequenceData ? state.sequenceData.slice_count : 24;
            if (el.sliceIndexLabel) el.sliceIndexLabel.innerText = `Slice #${state.currentSliceIdx + 1} / ${totalSlices}`;
            if (el.scrubVal) el.scrubVal.innerText = `Slice ${state.currentSliceIdx + 1}`;

            updateActiveStripCell();

            const url = `/slice?exam_type=${state.currentExam}&slice_idx=${state.currentSliceIdx}&motion_severity=${state.currentSeverity}&operating_mode=${state.operatingMode}&model_type=${state.currentModel}`;
            const res = await fetch(url);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            state.currentSliceData = data;

            // Viewports
            if (el.viewSpatial && data.spatial_png_b64) el.viewSpatial.src = 'data:image/png;base64,' + data.spatial_png_b64;
            if (el.viewFourier && data.fourier_png_b64) el.viewFourier.src = 'data:image/png;base64,' + data.fourier_png_b64;
            if (el.viewCam && data.cam_overlay_b64) el.viewCam.src = 'data:image/png;base64,' + data.cam_overlay_b64;

            // Diagnostic Quality Radial Gauge
            updateRadialGauge(data.quality_score);

            // Forensic Telemetry
            const tel = data.telemetry || {};
            if (el.repSnr) el.repSnr.innerText = tel.rayleigh_snr_db !== undefined ? `${tel.rayleigh_snr_db.toFixed(1)} dB` : '--';
            if (el.repQi1) el.repQi1.innerText = tel.mortamet_qi1 !== undefined ? tel.mortamet_qi1.toFixed(4) : '--';
            if (el.repDispersion) el.repDispersion.innerText = tel.dispersion_ratio !== undefined ? `${tel.dispersion_ratio.toFixed(2)}x` : '--';
            if (el.repDominantAxis) el.repDominantAxis.innerText = tel.dominant_ghosting_axis ? tel.dominant_ghosting_axis.toUpperCase() : 'VERTICAL';

            // Gate Alpha Bar
            const alphaSpatial = tel.alpha_spatial !== undefined ? tel.alpha_spatial : (state.currentModel === 'spatial_baseline' ? 1.0 : 0.58);
            const alphaSpectral = tel.alpha_spectral !== undefined ? tel.alpha_spectral : (state.currentModel === 'spatial_baseline' ? 0.0 : 0.42);

            if (el.repAlphaGate) {
                if (state.currentModel === 'spatial_baseline') {
                    el.repAlphaGate.innerText = 'α=1.000 (Spatial 100% / Spectral 0% Uncoupled)';
                } else {
                    el.repAlphaGate.innerText = `α=${alphaSpatial.toFixed(3)} (S: ${(alphaSpatial * 100).toFixed(0)}% / F: ${(alphaSpectral * 100).toFixed(0)}%)`;
                }
            }
            if (el.alphaSpatialBar) el.alphaSpatialBar.style.width = (alphaSpatial * 100) + '%';
            if (el.alphaSpectralBar) el.alphaSpectralBar.style.width = (alphaSpectral * 100) + '%';

            // Probabilities
            if (el.repPCaution) el.repPCaution.innerText = data.p_caution !== undefined ? data.p_caution.toFixed(3) : '--';
            if (el.repPRepeat) el.repPRepeat.innerText = data.p_repeat !== undefined ? data.p_repeat.toFixed(3) : '--';

            // Radiology Narrative Report
            renderRadiologyReport(data);

        } catch (err) {
            console.error('Error loading slice detail:', err);
        }
    }

    // Radial SVG Gauge
    function updateRadialGauge(score) {
        if (!el.gaugeProgress || !el.gaugeScoreVal) return;

        const circumference = 2 * Math.PI * 54;
        const offset = circumference * (1 - Math.min(1.0, Math.max(0.0, score)));
        el.gaugeProgress.style.strokeDashoffset = offset;

        if (score >= 0.70) {
            el.gaugeProgress.style.stroke = 'var(--color-success)';
        } else if (score >= 0.40) {
            el.gaugeProgress.style.stroke = 'var(--color-warning)';
        } else {
            el.gaugeProgress.style.stroke = 'var(--color-error)';
        }

        el.gaugeScoreVal.innerText = score.toFixed(3);

        const tau0 = state.operatingMode === 'balanced' ? 0.50 : 0.30;
        const delta = score - tau0;
        if (el.gaugeThresholdDelta) {
            el.gaugeThresholdDelta.innerText = (delta >= 0 ? '+' : '') + delta.toFixed(3) + ' vs τ';
            el.gaugeThresholdDelta.style.color = delta >= 0 ? 'var(--color-success)' : 'var(--color-error)';
        }
    }

    // Render Radiology Structured Report
    function renderRadiologyReport(data) {
        if (!el.radiologyReportBox) return;

        const rep = data.report || {};
        const subject = state.sequenceData ? state.sequenceData.subject : 'MRI Patient';
        const dateStr = new Date().toISOString().replace('T', ' ').substring(0, 19) + ' UTC';
        const qVal = data.quality_score ? data.quality_score.toFixed(3) : '0.000';
        const sevName = rep.severity_name || (data.predicted_severity === 0 ? 'Diagnostic (No Motion)' : (data.predicted_severity === 1 ? 'Moderate (Diagnostic with Caution)' : 'Severe (Non-Diagnostic)'));
        const action = rep.recommended_action || (data.predicted_severity === 0 ? 'PASS' : (data.predicted_severity === 1 ? 'NOTIFY_OPERATOR' : 'TRIGGER_RESCAN'));

        const finding = rep.radiology_finding_text || `Slice #${state.currentSliceIdx + 1} motion assessment: ${sevName}. Quality Index Q=${qVal}.`;

        const reportText = [
            `======================================================`,
            `CLINICAL MRI MOTION QUALITY GATE // PACS AUDIT REPORT`,
            `======================================================`,
            `STATION: SIEMENS-PRISMA-3T // AE: MOTION_GATE_01`,
            `TIMESTAMP:     ${dateStr}`,
            `ACTIVE MODEL:  ${data.model_name || (state.currentModel === 'dual_domain' ? 'Dual-Domain Motion Gate' : 'Spatial Baseline')}`,
            `PATIENT/SERIES: ${subject}`,
            `SEQUENCE TYPE:  Axial High-Resolution FSE / GRE`,
            `OPERATING MODE: ${state.operatingMode.toUpperCase()}`,
            `SLICE NUMBER:   #${state.currentSliceIdx + 1} of ${state.sequenceData ? state.sequenceData.slice_count : 24}`,
            `======================================================`,
            `DIAGNOSTIC METRICS:`,
            `  * Continuous Quality Index Q: ${qVal} [0.0 - 1.0]`,
            `  * Motion Grading Verdict:      ${sevName}`,
            `  * Rayleigh-Corrected SNR:     ${data.telemetry ? data.telemetry.rayleigh_snr_db.toFixed(1) : '--'} dB`,
            `  * Mortamet QI_1 Ghost Metric: ${data.telemetry ? data.telemetry.mortamet_qi1.toFixed(4) : '--'}`,
            `  * PE Dispersion Ratio:        ${data.telemetry ? data.telemetry.dispersion_ratio.toFixed(2) : '--'}x`,
            `  * Fusion Weight Alpha:        Spatial ${(data.telemetry ? data.telemetry.alpha_spatial * 100 : 58).toFixed(0)}% / Spectral ${(data.telemetry ? data.telemetry.alpha_spectral * 100 : 42).toFixed(0)}%`,
            `======================================================`,
            `FINDINGS & EXPLAINABILITY ATTRIBUTION:`,
            `  ${finding}`,
            `======================================================`,
            `PACS DISPOSITION & ACTION:`,
            `  VERDICT: [${action}]`,
            `  ${action === 'PASS' ? 'Sequence integrity verified. Approved for direct PACS storage and diagnostic sign-off.' : (action === 'NOTIFY_OPERATOR' ? 'Marginal motion detected. Flagged for radiologist awareness.' : 'SEVERE CORRUPTION DETECTED. Interlock active: Immediate sequence re-acquisition ordered before table release.')}`,
            `======================================================`
        ].join('\n');

        el.radiologyReportBox.innerText = reportText;
    }

    // Window / Level Adjustments
    function applyWindowLevel() {
        if (!el.viewSpatial) return;
        const b = state.windowLevel.brightness;
        const c = state.windowLevel.contrast;
        el.viewSpatial.style.filter = `contrast(${c}%) brightness(${b}%)`;
        if (el.valBrightness) el.valBrightness.innerText = `${b}%`;
        if (el.valContrast) el.valContrast.innerText = `${c}%`;
    }

    function setWindowLevelPreset(preset) {
        if (preset === 'standard') {
            state.windowLevel = { brightness: 100, contrast: 100 };
        } else if (preset === 'high_contrast') {
            state.windowLevel = { brightness: 110, contrast: 160 };
        } else if (preset === 'bone_edge') {
            state.windowLevel = { brightness: 90, contrast: 220 };
        } else {
            state.windowLevel = { brightness: 100, contrast: 100 };
        }
        if (el.sliderBrightness) el.sliderBrightness.value = state.windowLevel.brightness;
        if (el.sliderContrast) el.sliderContrast.value = state.windowLevel.contrast;
        applyWindowLevel();
    }

    // Authentic Crosshair Pixel Tracking (Genuine Pixel Sampling from Offscreen Canvas)
    function initCrosshair() {
        if (!el.viewSpatialWrap) return;

        el.viewSpatialWrap.addEventListener('mousemove', (e) => {
            if (!state.crosshairEnabled) return;
            const rect = el.viewSpatialWrap.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;

            if (el.crosshairH) {
                el.crosshairH.style.display = 'block';
                el.crosshairH.style.top = y + 'px';
            }
            if (el.crosshairV) {
                el.crosshairV.style.display = 'block';
                el.crosshairV.style.left = x + 'px';
            }

            const normX = Math.round((x / rect.width) * 255);
            const normY = Math.round((y / rect.height) * 255);

            // Sample real pixel intensity from canvas
            let rawSignal = '--';
            try {
                const clampedX = Math.max(0, Math.min(255, normX));
                const clampedY = Math.max(0, Math.min(255, normY));
                const pixelData = pixelCtx.getImageData(clampedX, clampedY, 1, 1).data;
                rawSignal = (pixelData[0] / 255.0).toFixed(3);
            } catch (err) {
                rawSignal = '--';
            }

            if (el.spatialHud) {
                el.spatialHud.innerText = `X: ${normX} | Y: ${normY} | S(x,y): ${rawSignal}`;
            }
        });

        el.viewSpatialWrap.addEventListener('mouseleave', () => {
            if (el.crosshairH) el.crosshairH.style.display = 'none';
            if (el.crosshairV) el.crosshairV.style.display = 'none';
        });
    }

    // Cine Playback
    function toggleCine() {
        if (state.isPlayingCine) {
            pauseCine();
        } else {
            playCine();
        }
    }

    function playCine() {
        if (!state.sequenceData) return;
        state.isPlayingCine = true;
        if (el.btnPlayCine) {
            el.btnPlayCine.innerText = '⏸';
            el.btnPlayCine.classList.add('active');
        }

        const intervalMs = Math.round(1000 / state.cineFps);
        state.cineTimer = setInterval(() => {
            const total = state.sequenceData.slice_count;
            state.currentSliceIdx = (state.currentSliceIdx + 1) % total;
            if (el.sliceSlider) el.sliceSlider.value = state.currentSliceIdx;
            loadSliceDetail();
        }, intervalMs);
    }

    function pauseCine() {
        state.isPlayingCine = false;
        if (state.cineTimer) {
            clearInterval(state.cineTimer);
            state.cineTimer = null;
        }
        if (el.btnPlayCine) {
            el.btnPlayCine.innerText = '▶';
            el.btnPlayCine.classList.remove('active');
        }
    }

    function stepSlice(delta) {
        pauseCine();
        if (!state.sequenceData) return;
        const total = state.sequenceData.slice_count;
        state.currentSliceIdx = (state.currentSliceIdx + delta + total) % total;
        if (el.sliceSlider) el.sliceSlider.value = state.currentSliceIdx;
        loadSliceDetail();
    }

    function onSelectSlice(idx) {
        pauseCine();
        state.currentSliceIdx = idx;
        if (el.sliceSlider) el.sliceSlider.value = idx;
        loadSliceDetail();
    }

    // Switch Handlers
    function switchExam(examKey) {
        pauseCine();
        state.currentExam = examKey;
        state.currentSliceIdx = 0;
        state.currentSeverity = 0;
        updateSeverityButtons(0);
        loadSequence();
    }

    function switchProfile(profKey) {
        state.currentProfile = profKey;
        if (el.profileButtonsGroup) {
            Array.from(el.profileButtonsGroup.children).forEach(btn => {
                if (btn.id === 'btn-' + profKey) btn.classList.add('active');
                else btn.classList.remove('active');
            });
        }
        loadSequence();
    }

    function switchSeverity(sev) {
        state.currentSeverity = sev;
        updateSeverityButtons(sev);
        loadSliceDetail();
    }

    function updateSeverityButtons(sev) {
        if (el.severityButtonsGroup) {
            Array.from(el.severityButtonsGroup.children).forEach((btn, idx) => {
                if (idx === sev) btn.classList.add('active');
                else btn.classList.remove('active');
            });
        }
    }

    function switchOperatingMode(modeKey) {
        state.operatingMode = modeKey;
        if (el.operatingModeGroup) {
            Array.from(el.operatingModeGroup.children).forEach(btn => {
                if (btn.id === 'btn-mode-' + modeKey) btn.classList.add('active');
                else btn.classList.remove('active');
            });
        }

        if (el.badgeOperatingMode) {
            el.badgeOperatingMode.innerText = modeKey === 'balanced' ? 'BALANCED' : 'HIGH-SENSITIVITY';
        }

        loadSequence();
    }

    // Copy Radiology Report
    function copyRadiologyReport() {
        if (!el.radiologyReportBox) return;
        const text = el.radiologyReportBox.innerText;
        navigator.clipboard.writeText(text).then(() => {
            showToast('📋 Radiology Audit Report copied to clipboard!');
        }).catch(err => {
            console.error('Clipboard copy failed:', err);
            showToast('⚠️ Copy failed: ' + err);
        });
    }

    // Re-Scan Order Hazard Modal
    function triggerRescanAlert() {
        const subject = state.sequenceData ? state.sequenceData.subject : 'MRI Exam';
        const msg = `🚨 [CRITICAL PACS QUALITY GATE RE-ACQUISITION ORDER]\n\n` +
                    `ACTIVE SERIES: ${subject}\n` +
                    `REASON: Severe Phase-Ghosting Discontinuity (Q < 0.40)\n` +
                    `ACTION: ABORT PATIENT RETRACTION & RE-ACQUIRE IMMEDIATELY.\n\n` +
                    `TECHNOLOGIST GUIDANCE:\n` +
                    `1. Instruct patient regarding swallowing/head tremor.\n` +
                    `2. Verify immobilization cushions & anterior coil placement.\n` +
                    `3. Engage PROPELLER / BLADE blade-trajectory or trigger breath-hold training before re-scanning.`;
        alert(msg);
    }

    // Toast Notification
    function showToast(msg) {
        if (!el.astryxToast || !el.toastMsg) return;
        el.toastMsg.innerText = msg;
        el.astryxToast.style.display = 'flex';
        setTimeout(() => {
            el.astryxToast.style.display = 'none';
        }, 3200);
    }

    // Benchmark Sample Gallery
    async function loadGallery() {
        try {
            const res = await fetch('/api/sample_gallery');
            if (!res.ok) return;
            state.allGallerySamples = await res.json();
            renderFilteredGallery(state.allGallerySamples);
        } catch (err) {
            console.error('Failed to load gallery samples:', err);
        }
    }

    function filterGallery(categoryKey) {
        document.querySelectorAll('.gallery-filter-btn').forEach(b => b.classList.remove('active'));
        const activeBtn = document.getElementById('filter-' + categoryKey);
        if (activeBtn) activeBtn.classList.add('active');

        if (categoryKey === 'all') {
            renderFilteredGallery(state.allGallerySamples);
        } else if (categoryKey === 'brain') {
            renderFilteredGallery(state.allGallerySamples.filter(s => s.category.includes('Brain') || s.category.includes('Cranial')));
        } else if (categoryKey === 'knee') {
            renderFilteredGallery(state.allGallerySamples.filter(s => s.category.includes('Knee') || s.category.includes('Musculoskeletal')));
        } else if (categoryKey === 'spine') {
            renderFilteredGallery(state.allGallerySamples.filter(s => s.category.includes('Spinal') || s.category.includes('Cord')));
        } else if (categoryKey === 'cardiac') {
            renderFilteredGallery(state.allGallerySamples.filter(s => s.title.includes('Cardiac')));
        } else if (categoryKey === 'prostate') {
            renderFilteredGallery(state.allGallerySamples.filter(s => s.title.includes('Prostate')));
        } else if (categoryKey === 'mrart') {
            renderFilteredGallery(state.allGallerySamples.filter(s => s.title.includes('MR-ART')));
        }
    }

    function renderFilteredGallery(samples) {
        if (!el.galleryContainer) return;
        el.galleryContainer.innerHTML = '';

        samples.forEach(s => {
            const card = document.createElement('div');
            card.className = 'gallery-card';

            const badgeBg = s.triage_action === 'ACCEPT' ? 'color-mix(in srgb, var(--color-success) 15%, transparent)' : (s.triage_action === 'CAUTION' ? 'color-mix(in srgb, var(--color-warning) 15%, transparent)' : 'color-mix(in srgb, var(--color-error) 15%, transparent)');
            const badgeColor = s.triage_action === 'ACCEPT' ? 'var(--color-success)' : (s.triage_action === 'CAUTION' ? 'var(--color-warning)' : 'var(--color-error)');
            const badgeBorder = s.triage_action === 'ACCEPT' ? 'var(--color-success)' : (s.triage_action === 'CAUTION' ? 'var(--color-warning)' : 'var(--color-error)');

            card.innerHTML = `
                <div class="gallery-card-top">
                    <span class="gallery-id">${s.id.toUpperCase()}</span>
                    <span class="gallery-action-badge" style="background:${badgeBg}; color:${badgeColor}; border:1px solid ${badgeBorder};">${s.triage_action}</span>
                </div>
                <div class="gallery-card-title">${s.title}</div>
                <div class="gallery-card-sub">${s.category} | ${s.patient_id}</div>
                <div class="gallery-thumbs-row">
                    <div class="gallery-thumb-item">
                        <img src="data:image/png;base64,${s.spatial_png_b64}" alt="Slice">
                        <div class="gallery-thumb-label">Slice I(x,y)</div>
                    </div>
                    <div class="gallery-thumb-item">
                        <img src="data:image/png;base64,${s.fourier_png_b64}" alt="Fourier">
                        <div class="gallery-thumb-label">2D FFT Log|k|</div>
                    </div>
                    <div class="gallery-thumb-item">
                        <img src="data:image/png;base64,${s.cam_png_b64 || s.cam_overlay_b64}" alt="CAM">
                        <div class="gallery-thumb-label">Grad-CAM</div>
                    </div>
                </div>
                <div class="gallery-card-metrics">
                    <span>True: <strong>L${s.true_severity}</strong> | Pred: <strong>L${s.predicted_severity}</strong></span>
                    <span>Q: <strong>${s.quality_score.toFixed(3)}</strong></span>
                </div>
                <div class="gallery-card-notes">${s.clinical_notes}</div>
            `;

            card.onclick = () => {
                if (el.viewSpatial) el.viewSpatial.src = 'data:image/png;base64,' + s.spatial_png_b64;
                if (el.viewFourier) el.viewFourier.src = 'data:image/png;base64,' + s.fourier_png_b64;
                if (el.viewCam) el.viewCam.src = 'data:image/png;base64,' + (s.cam_png_b64 || s.cam_overlay_b64);
                updateRadialGauge(s.quality_score);
                if (el.sliceIndexLabel) el.sliceIndexLabel.innerText = `Sample: ${s.id.toUpperCase()}`;
                showToast(`Loaded ${s.title} into inspection viewports`);
            };

            el.galleryContainer.appendChild(card);
        });
    }

    // Keyboard Shortcuts
    function initKeyboardNavigation() {
        window.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') {
                return;
            }

            if (e.key === 'ArrowLeft') {
                e.preventDefault();
                stepSlice(-1);
            } else if (e.key === 'ArrowRight') {
                e.preventDefault();
                stepSlice(1);
            } else if (e.key === ' ') {
                e.preventDefault();
                toggleCine();
            } else if (e.key === '1') {
                switchModel('dual_domain');
            } else if (e.key === '2') {
                switchModel('spatial_baseline');
            } else if (e.key === 'm' || e.key === 'M') {
                switchOperatingMode(state.operatingMode === 'balanced' ? 'high_sensitivity_neuro' : 'balanced');
            } else if (e.key === 'w' || e.key === 'W') {
                setWindowLevelPreset('reset');
            } else if (e.key === 'c' || e.key === 'C') {
                state.crosshairEnabled = !state.crosshairEnabled;
                showToast(`Crosshair ${state.crosshairEnabled ? 'Enabled' : 'Disabled'}`);
            }
        });
    }

    async function handleMriUpload(input) {
        if (!input || !input.files || !input.files.length) return;
        const file = input.files[0];
        const formData = new FormData();
        formData.append('file', file);

        const uploadBtn = document.getElementById('btn-upload-mri');
        if (uploadBtn) {
            uploadBtn.disabled = true;
            uploadBtn.innerText = 'Uploading...';
        }

        try {
            const res = await fetch('/api/upload_mri', { method: 'POST', body: formData });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

            if (state.config && state.config.cohorts) {
                state.config.cohorts.unshift({
                    id: data.exam_id,
                    name: data.name,
                    group: data.group || 'Uploaded Scans',
                    slice_count: data.slice_count
                });
                renderCohortSelect(state.config.cohorts);
            }
            state.currentExam = data.exam_id;
            state.currentSliceIdx = 0;
            if (el.examSelect) el.examSelect.value = data.exam_id;

            showToast(`Loaded ${file.name} (${data.slice_count} slice${data.slice_count > 1 ? 's' : ''})`);
            await loadSequence();
        } catch (err) {
            console.error('Upload error:', err);
            showToast(`Upload failed: ${err.message}`);
        } finally {
            if (uploadBtn) {
                uploadBtn.disabled = false;
                uploadBtn.innerText = 'Upload MRI';
            }
            input.value = '';
        }
    }

    // Expose Global Handlers for HTML event attributes
    window.handleMriUpload = handleMriUpload;
    window.switchModel = switchModel;
    window.switchExam = switchExam;
    window.switchProfile = switchProfile;
    window.switchSeverity = switchSeverity;
    window.switchOperatingMode = switchOperatingMode;
    window.onSlideSlice = (val) => onSelectSlice(parseInt(val, 10));
    window.toggleCine = toggleCine;
    window.stepSlice = stepSlice;
    window.copyRadiologyReport = copyRadiologyReport;
    window.triggerRescanAlert = triggerRescanAlert;
    window.setWindowLevelPreset = setWindowLevelPreset;
    window.filterGallery = filterGallery;

    // Window / Level Sliders
    window.onBrightnessChange = function (val) {
        state.windowLevel.brightness = parseInt(val, 10);
        applyWindowLevel();
    };

    window.onContrastChange = function (val) {
        state.windowLevel.contrast = parseInt(val, 10);
        applyWindowLevel();
    };

    // Initialization
    window.addEventListener('DOMContentLoaded', () => {
        initElements();
        initCrosshair();
        initKeyboardNavigation();
        loadConfigurationSchema();
        loadGallery();
    });

})();
