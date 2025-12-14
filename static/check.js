// ---------------------------
// IMAGE PREVIEW
// ---------------------------
document.getElementById("fileInput").addEventListener("change", function () {
    const file = this.files[0];
    if (file) {
        const url = URL.createObjectURL(file);
        document.getElementById("previewImg").src = url;
    }
});

// ---------------------------
// CHECK DOCUMENT BUTTON (ANALYZE)
// ---------------------------
document.getElementById("uploadBtn").addEventListener("click", async () => {
    const fileInput = document.getElementById("fileInput");
    const resultBox = document.getElementById("resultBox");

    if (!fileInput.files.length) {
        alert("Please select an image first!");
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append("file", file);

    // Show result section
    resultBox.style.display = "block";
    document.getElementById("status").innerText = "Processing...";
    document.getElementById("prob").innerText = "";
    document.getElementById("ocrName").innerText = "--";
    document.getElementById("ocrDOB").innerText = "--";
    document.getElementById("ocrGender").innerText = "--";
    document.getElementById("ocrAadhaar").innerText = "--";
    document.getElementById("ocrAddress").innerText = "--";
    document.getElementById("precision").innerText = "Precision: --";
    document.getElementById("recall").innerText = "Recall: --";
    document.getElementById("f1").innerText = "F1 Score: --";

    try {
        const response = await fetch("/analyze", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        // ---- BASIC STATUS ----
        document.getElementById("status").innerText = data.status;
        document.getElementById("prob").innerText = "Confidence: " + data.confidence + "%";

        // ---- OCR FIELDS ----
        document.getElementById("ocrName").innerText = data.ocr_name || "--";
        document.getElementById("ocrDOB").innerText = data.ocr_dob || "--";
        document.getElementById("ocrGender").innerText = data.ocr_gender || "--";
        document.getElementById("ocrAadhaar").innerText = data.ocr_aadhaar || "--";
        document.getElementById("ocrAddress").innerText = data.ocr_address || "--";

        // ---- METRICS ----
        document.getElementById("precision").innerText = "Precision: " + data.precision;
        document.getElementById("recall").innerText = "Recall: " + data.recall;
        document.getElementById("f1").innerText = "F1 Score: " + data.f1_score;

    } catch (error) {
        console.error("Analyze error:", error);
        document.getElementById("status").innerText = "Error occurred!";
    }
});
