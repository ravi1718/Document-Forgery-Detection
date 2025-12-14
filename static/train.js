// ------------------------------
// Upload REAL images
// ------------------------------
document.getElementById("uploadRealBtn").onclick = async () => {
    const files = document.getElementById("realFiles").files;
    if (files.length === 0) return alert("Select at least one file!");

    let formData = new FormData();
    formData.append("label", "real");

    for (let i = 0; i < files.length; i++) {
        formData.append("file", files[i]);   // <-- MUST be "file"
    }

    const res = await fetch("/upload_train", {
        method: "POST",
        body: formData
    });

    const data = await res.json();
    console.log(data);
    alert("Uploaded Real Images: " + JSON.stringify(data));
};


// ------------------------------
// Upload FAKE images
// ------------------------------
document.getElementById("uploadFakeBtn").onclick = async () => {
    const files = document.getElementById("fakeFiles").files;
    if (files.length === 0) return alert("Select at least one file!");

    let formData = new FormData();
    formData.append("label", "fake");

    for (let i = 0; i < files.length; i++) {
        formData.append("file", files[i]);   // <-- MUST be "file"
    }

    const res = await fetch("/upload_train", {
        method: "POST",
        body: formData
    });

    const data = await res.json();
    console.log(data);
    alert("Uploaded Fake Images: " + JSON.stringify(data));
};


// ------------------------------
// Start training
// ------------------------------
document.getElementById("startTrainBtn").onclick = async () => {
    const epochs = document.getElementById("epochs").value || 5;
    const batchSize = document.getElementById("batchSize").value || 16;

    const res = await fetch("/start_train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            epochs: parseInt(epochs),
            batch_size: parseInt(batchSize)
        })
    });

    const data = await res.json();
    console.log(data);

    if (data.error) {
        alert("Training Error: " + data.error);
        return;
    }

    alert("Training Started");

    // Start polling
    updateTrainingStatus();
};


// ------------------------------
// Poll training status
// ------------------------------
async function updateTrainingStatus() {
    const res = await fetch("/train_status");
    const data = await res.json();

    document.getElementById("trainStatusText").innerText = "Status: " + data.message;
    document.getElementById("trainProgressText").innerText = "Progress: " + Math.round(data.progress * 100);

    if (data.running) {
        setTimeout(updateTrainingStatus, 2000);
    } else {
        alert("Training Completed!");
    }
}
