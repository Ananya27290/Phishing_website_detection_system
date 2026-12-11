document.addEventListener("DOMContentLoaded", async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const currentUrl = tab.url;
  document.getElementById("url").textContent = currentUrl;

  if (!currentUrl.startsWith("http")) {
    document.getElementById("status").textContent = "INTERNAL BROWSER PAGE";
    return;
  }

  try {
    const res = await fetch("http://localhost:8000/api/v1/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: currentUrl })
    });
    const data = await res.json();

    const statusEl = document.getElementById("status");
    statusEl.textContent = `${data.threat_level} (${data.confidence}%)`;
    statusEl.className = `badge ${data.is_phishing ? "danger" : "safe"}`;

    // Render SHAP feature impacts
    const shapEl = document.getElementById("shap-list");
    shapEl.innerHTML = "";
    (data.shap_explanation || []).slice(0, 3).forEach(item => {
      const li = document.createElement("li");
      const sign = item.impact >= 0 ? "+" : "";
      li.textContent = `${item.feature}: ${sign}${item.impact.toFixed(4)}`;
      shapEl.appendChild(li);
    });

    // Render rule-based explanations
    const listEl = document.getElementById("reasons");
    listEl.innerHTML = "";
    (data.explanation || []).slice(0, 3).forEach(reason => {
      const li = document.createElement("li");
      li.textContent = reason;
      listEl.appendChild(li);
    });

    document.getElementById("meta").innerHTML = 
      `<span>Engine: ONNX + SHAP</span><span>${data.latency_ms} ms (${data.cached ? "Cached" : "Live"})</span>`;
  } catch (err) {
    document.getElementById("status").textContent = "API Offline - Start Uvicorn";
  }
});
