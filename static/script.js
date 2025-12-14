// script.js - handles file upload for check page
document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("fileInput");
  const uploadBtn = document.getElementById("uploadBtn");
  const previewImg = document.getElementById("previewImg");

  function setStatus(text) {
    document.getElementById("status").innerText = text;
  }
  function setMetrics(p, r, f1) {
    document.getElementById("precision").innerText = p;
    document.getElementById("recall").innerText = r;
    document.getElementById("f1").innerText = f1;
  }

  fileInput?.addEventListener("change", (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    const url = URL.createObjectURL(f);
    previewImg.src = url;
  });

  uploadBtn?.addEventListener("click", async () => {
    if (!fileInput.files.length) {
      alert("Please select an image first.");
      return;
    }

    const fd = new FormData();
    fd.append("file", fileInput.files[0]);

    setStatus("Processing...");
    document.getElementById("prob").innerText = "";

    try {
      const res = await fetch("/analyze", { method: "POST", body: fd });
      if (!res.ok) {
        const txt = await res.text();
        setStatus("Error: " + txt);
        return;
      }
      const data = await res.json();
      setStatus(data.status + (data.classifier_label ? " (" + (data.classifier_label) + ")" : ""));
      document.getElementById("prob").innerText = "Confidence: " + data.confidence;

      // OCR fields
      document.getElementById("ocrName").innerText = data.ocr_name || "--";
      document.getElementById("ocrDOB").innerText = data.ocr_dob || "--";
      document.getElementById("ocrGender").innerText = data.ocr_gender || "--";
      document.getElementById("ocrAadhaar").innerText = data.ocr_aadhaar || "--";
      document.getElementById("ocrText").innerText = data.ocr_text || "--";

      // Metrics
      document.getElementById("precision").innerText = data.precision ?? "--";
      document.getElementById("recall").innerText = data.recall ?? "--";
      document.getElementById("f1").innerText = data.f1_score ?? "--";
    } catch (err) {
      console.error(err);
      setStatus("Error running analysis");
    }
  });
});
