const els = {
  exampleSelect: document.getElementById("exampleSelect"),
  dpdMin: document.getElementById("dpdMin"),
  dpdMax: document.getElementById("dpdMax"),
  periodDays: document.getElementById("periodDays"),
  retryCount: document.getElementById("retryCount"),
  modelName: document.getElementById("modelName"),
  runtimeSelect: document.getElementById("runtimeSelect"),
  modalConfig: document.getElementById("modalConfig"),
  modalAdapterPath: document.getElementById("modalAdapterPath"),
  modalEvalCap: document.getElementById("modalEvalCap"),
  modalPromptMode: document.getElementById("modalPromptMode"),
  maxAttempts: document.getElementById("maxAttempts"),
  candidateCountK: document.getElementById("candidateCountK"),
  samplingProfile: document.getElementById("samplingProfile"),
  strictJsonOnly: document.getElementById("strictJsonOnly"),
  rejectTrailingText: document.getElementById("rejectTrailingText"),
  enableRepair: document.getElementById("enableRepair"),
  moreInfo: document.getElementById("moreInfo"),
  runBtn: document.getElementById("runBtn"),
  runMeta: document.getElementById("runMeta"),
  constraintsView: document.getElementById("constraintsView"),
  promptView: document.getElementById("promptView"),
  rawView: document.getElementById("rawView"),
  jsonView: document.getElementById("jsonView"),
  validationHeader: document.getElementById("validationHeader"),
  errorList: document.getElementById("errorList"),
  scoreHeader: document.getElementById("scoreHeader"),
  scoreMeta: document.getElementById("scoreMeta"),
  scoreCategoryView: document.getElementById("scoreCategoryView"),
  scoreFailures: document.getElementById("scoreFailures"),
  finalVerdict: document.getElementById("finalVerdict"),
  s1: document.getElementById("s1"),
  s2: document.getElementById("s2"),
  s3: document.getElementById("s3"),
  s4: document.getElementById("s4"),
};

let examples = [];

function setStep(stepEl, mode) {
  stepEl.className = `badge ${mode}`;
}

function resetSteps() {
  [els.s1, els.s2, els.s3, els.s4].forEach((e) => setStep(e, "idle"));
  els.finalVerdict.className = "verdict idle";
  els.finalVerdict.textContent = "Waiting";
  els.scoreHeader.className = "status idle";
  els.scoreHeader.textContent = "No run yet";
  els.scoreMeta.textContent = "";
  els.scoreCategoryView.textContent = "(Run to view score categories)";
  els.scoreFailures.innerHTML = "";
}

function pretty(value) {
  return JSON.stringify(value, null, 2);
}

function fillFromExample(index) {
  const ex = examples[index];
  if (!ex) return;
  const input = ex.input;
  els.dpdMin.value = input.dpd_min;
  els.dpdMax.value = input.dpd_max;
  els.periodDays.value = input.campaign_period_days;
  els.moreInfo.value = input.more_information || "";
}

async function loadExamples() {
  const res = await fetch("/api/examples");
  const data = await res.json();
  examples = data.examples || [];

  for (let i = 0; i < examples.length; i += 1) {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = examples[i].name;
    els.exampleSelect.appendChild(opt);
  }
}

function renderErrors(errors) {
  els.errorList.innerHTML = "";
  for (const err of errors) {
    const li = document.createElement("li");
    li.textContent = err;
    els.errorList.appendChild(li);
  }
}

function renderScoreFailures(failedChecks) {
  els.scoreFailures.innerHTML = "";
  for (const item of failedChecks) {
    const li = document.createElement("li");
    li.textContent = `[${item.category}] ${item.check_id}: ${item.detail}`;
    els.scoreFailures.appendChild(li);
  }
}

function syncRuntimeUi() {
  const runtime = els.runtimeSelect.value || "local";
  els.modalConfig.style.display = runtime === "modal" ? "block" : "none";
  els.modelName.disabled = runtime === "modal";
}

async function runPipeline() {
  resetSteps();
  els.runBtn.disabled = true;
  els.runMeta.textContent = "Running...";

  const input = {
    dpd_min: Number(els.dpdMin.value),
    dpd_max: Number(els.dpdMax.value),
    campaign_period_days: Number(els.periodDays.value),
    more_information: els.moreInfo.value.trim(),
  };

  setStep(els.s1, "ok");

  const payload = {
    runtime: els.runtimeSelect.value || "local",
    model: els.modelName.value.trim() || "qwen2.5:3b",
    retries: Number(els.retryCount.value || 1),
    input,
  };
  if (payload.runtime === "modal") {
    payload.modal_adapter_path = (els.modalAdapterPath.value || "").trim();
    payload.modal_eval_max_new_tokens = Number(els.modalEvalCap.value || 0);
    payload.modal_prompt_mode = (els.modalPromptMode.value || "concise").trim();
    payload.max_attempts = Number(els.maxAttempts.value || 3);
    payload.candidate_count_k = Number(els.candidateCountK.value || 1);
    payload.sampling_profile = (els.samplingProfile.value || "deterministic").trim();
    payload.strict_json_only = Boolean(els.strictJsonOnly.checked);
    payload.reject_trailing_text = Boolean(els.rejectTrailingText.checked);
    payload.enable_repair = Boolean(els.enableRepair.checked);
  }

  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Run failed");
    }

    setStep(els.s2, "ok");

    els.constraintsView.textContent = pretty(data.derived_constraints || {});
    els.promptView.textContent = data.full_prompt || "";
    els.rawView.textContent = data.model_output_text || "";

    if (data.model_output_json) {
      setStep(els.s3, "ok");
      els.jsonView.textContent = pretty(data.model_output_json);
    } else {
      setStep(els.s3, "bad");
      els.jsonView.textContent = data.json_parse_error || "Invalid JSON";
    }

    setStep(els.s4, data.validation.status === "PASS" ? "ok" : "bad");

    if (data.validation.status === "PASS") {
      els.validationHeader.className = "status pass";
      els.validationHeader.textContent = "PASS";
      els.finalVerdict.className = "verdict pass";
      els.finalVerdict.textContent = "PASS";
      renderErrors([]);
    } else {
      els.validationHeader.className = "status fail";
      els.validationHeader.textContent = "FAIL";
      els.finalVerdict.className = "verdict fail";
      els.finalVerdict.textContent = "FAIL";
      renderErrors(data.validation.errors || ["Unknown validation error"]);
    }

    const attempts = data.attempts ?? 0;
    const elapsed = data.elapsed_ms ?? 0;
    const runtime = data.runtime || payload.runtime || "local";
    const modalRun = data.modal_run_label ? ` | modal_run=${data.modal_run_label}` : "";
    const modalInvoked = data.modal_invoked ? "true" : "false";
    const strictFlags = runtime === "modal"
      ? ` | strict_json_only=${data.strict_json_only} | reject_trailing_text=${data.reject_trailing_text} | enable_repair=${data.enable_repair} | max_attempts=${data.max_attempts} | K=${data.candidate_count_k} | sampling=${data.sampling_profile}`
      : "";
    els.runMeta.textContent = `runtime=${runtime} | modal_invoked=${modalInvoked} | model=${data.model} | attempts=${attempts} | elapsed=${elapsed}ms${modalRun}${strictFlags}`;

    const scorecard = data.scorecard || {};
    const score = Number(scorecard.score ?? 0);
    const contractPass = Boolean(scorecard.contract_pass);
    const checksPassed = Number(scorecard.checks_passed ?? 0);
    const checksTotal = Number(scorecard.checks_total ?? 0);
    const checkPassRate = Number(scorecard.check_pass_rate ?? 0);
    const failedChecks = scorecard.failed_checks || [];

    els.scoreHeader.className = contractPass ? "status pass" : "status fail";
    els.scoreHeader.textContent = `${contractPass ? "Contract PASS" : "Contract FAIL"} | Score: ${score}/100`;
    const modalSummary = data.modal_summary || {};
    const strictPass = modalSummary.strict_contract_pass_rate;
    const validatorPass = modalSummary.validator_pass_rate;
    const repairRate = modalSummary.repair_success_rate;
    const p95 = modalSummary.p95_generation_latency_ms;
    const strictParts = runtime === "modal"
      ? ` | strict_contract_pass_rate=${strictPass ?? "n/a"}% | validator_pass_rate=${validatorPass ?? "n/a"}% | repair_success_rate=${repairRate ?? "n/a"}% | p95_ms=${p95 ?? "n/a"}`
      : "";
    els.scoreMeta.textContent = `checks=${checksPassed}/${checksTotal} | check_pass_rate=${checkPassRate}%${strictParts}`;
    els.scoreCategoryView.textContent = pretty(scorecard.categories || {});
    renderScoreFailures(failedChecks.slice(0, 25));
  } catch (err) {
    setStep(els.s2, "bad");
    setStep(els.s3, "bad");
    setStep(els.s4, "bad");
    els.validationHeader.className = "status fail";
    els.validationHeader.textContent = "FAIL";
    els.finalVerdict.className = "verdict fail";
    els.finalVerdict.textContent = "FAIL";
    renderErrors([String(err.message || err)]);
    els.scoreHeader.className = "status fail";
    els.scoreHeader.textContent = "Score unavailable";
    els.scoreMeta.textContent = "";
    els.scoreCategoryView.textContent = "(Run failed)";
    renderScoreFailures([]);
    els.runMeta.textContent = "Run failed";
  } finally {
    els.runBtn.disabled = false;
  }
}

els.exampleSelect.addEventListener("change", (ev) => {
  if (!ev.target.value) return;
  fillFromExample(Number(ev.target.value));
});

els.runBtn.addEventListener("click", runPipeline);
els.runtimeSelect.addEventListener("change", syncRuntimeUi);

(async () => {
  resetSteps();
  syncRuntimeUi();
  await loadExamples();
})();
