
// ========================================
// SmartSound AI - Frontend JavaScript
// ========================================

// HTML elements
const audioFile = document.getElementById("audioFile");
const browseBtn = document.getElementById("browseBtn");
const dropArea = document.getElementById("dropArea");
const audioPreview = document.getElementById("audioPreview");
const audioPlayer = document.getElementById("audioPlayer");
const fileName = document.getElementById("fileName");
const analyzeBtn = document.getElementById("analyzeBtn");
const resetBtn = document.getElementById("resetBtn");

const predictionText = document.getElementById("prediction");
const confidenceText = document.getElementById("confidence");
const circleValue = document.getElementById("circleValue");
const confidenceCircle = document.getElementById("confidenceCircle");
const confidenceBar = document.getElementById("confidenceBar");
const resultStatus = document.getElementById("resultStatus");
const alertBox = document.getElementById("alert");

const totalCount = document.getElementById("totalCount");
const warningCount = document.getElementById("warningCount");
const historyContainer = document.getElementById("history");
const clearHistoryBtn = document.getElementById("clearHistory");

const waveformCanvas = document.getElementById("waveform");

let selectedFile = null;
let audioURL = null;
let soundChart = null;


// ========================================
// Actual trained model categories
// ========================================

const categories = [
    "Emergency Alarm",
    "Vehicle Horn",
    "Children Playing Proxy",
    "Engine Idling Proxy"
];

const warningCategories = [
    "Emergency Alarm",
    "Vehicle Horn"
];


// ========================================
// Initialize analytics chart
// ========================================

const chartCanvas = document.getElementById("soundChart");

if (chartCanvas && typeof Chart !== "undefined") {

    soundChart = new Chart(chartCanvas, {
        type: "bar",

        data: {
            labels: [
                "Emergency Alarm",
                "Vehicle Horn",
                "Children Playing",
                "Engine Idling"
            ],

            datasets: [{
                label: "Number of Predictions",
                data: [0, 0, 0, 0],

                backgroundColor: [
                    "#913b5d",
                    "#347bb5",
                    "#8064a2",
                    "#4b9b83"
                ],

                borderRadius: 8
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        precision: 0
                    }
                }
            }
        }
    });
}


// ========================================
// Check warning category
// ========================================

function isWarning(prediction) {

    const name = String(prediction).toLowerCase();

    return warningCategories.some(category =>
        name === category.toLowerCase()
    );
}


// ========================================
// Update dashboard statistics and chart
// ========================================

function updateDashboard(history) {

    const total = history.length;

    const warnings = history.filter(item =>
        isWarning(item.prediction)
    ).length;

    totalCount.textContent = total;
    warningCount.textContent = warnings;

    if (soundChart) {

        const counts = categories.map(category => {

            return history.filter(item =>
                String(item.prediction).trim().toLowerCase() ===
                category.toLowerCase()
            ).length;

        });

        soundChart.data.datasets[0].data = counts;

        soundChart.update();
    }
}


// ========================================
// Load saved history from SQLite
// ========================================

async function loadHistory() {

    try {

        const response = await fetch("/history");

        if (!response.ok) {
            throw new Error("Unable to load history");
        }

        const history = await response.json();

        historyContainer.innerHTML = "";

        if (history.length === 0) {

            historyContainer.innerHTML =
                '<p class="empty-history">No recordings analyzed yet.</p>';

        } else {

            history.forEach(item => {

                const historyItem = document.createElement("div");
                historyItem.className = "history-item";

                const details = document.createElement("div");

                const name = document.createElement("h4");
                name.textContent = item.filename;

                const date = document.createElement("p");
                date.textContent = item.created_at;

                details.appendChild(name);
                details.appendChild(date);

                const result = document.createElement("div");

                const category = document.createElement("strong");
                category.textContent = item.prediction;

                const score = document.createElement("p");
                score.textContent = item.confidence + "% confidence";

                result.appendChild(category);
                result.appendChild(score);

                historyItem.appendChild(details);
                historyItem.appendChild(result);

                historyContainer.appendChild(historyItem);
            });
        }

        updateDashboard(history);

    } catch (error) {

        console.error("History error:", error);

        historyContainer.innerHTML =
            '<p class="empty-history">Could not load saved history.</p>';
    }
}


// ========================================
// Browse audio
// ========================================

browseBtn.addEventListener("click", () => {
    audioFile.click();
});

audioFile.addEventListener("change", () => {

    if (audioFile.files.length > 0) {
        selectAudio(audioFile.files[0]);
    }
});


// ========================================
// Drag and drop audio
// ========================================

dropArea.addEventListener("dragover", (event) => {

    event.preventDefault();
    dropArea.classList.add("dragging");

});

dropArea.addEventListener("dragleave", () => {

    dropArea.classList.remove("dragging");

});

dropArea.addEventListener("drop", (event) => {

    event.preventDefault();
    dropArea.classList.remove("dragging");

    const file = event.dataTransfer.files[0];

    if (file && file.type.startsWith("audio/")) {

        selectAudio(file);

    } else {

        alert("Please select a valid audio file.");
    }
});


// ========================================
// Select audio and show preview
// ========================================

function selectAudio(file) {

    selectedFile = file;

    if (audioURL) {
        URL.revokeObjectURL(audioURL);
    }

    audioURL = URL.createObjectURL(file);

    fileName.textContent = file.name;
    audioPlayer.src = audioURL;

    audioPreview.hidden = false;

    predictionText.textContent =
        "Click Analyze Audio to identify the sound.";

    confidenceText.textContent = "--";
    circleValue.textContent = "0%";

    confidenceBar.style.width = "0%";

    confidenceCircle.style.background =
        "conic-gradient(#347bb5 0deg, #e8eaf0 0deg)";

    resultStatus.textContent = "Audio selected";

    alertBox.textContent = "Ready for analysis.";

    drawWaveform(file);
}


// ========================================
// Draw audio waveform
// ========================================

async function drawWaveform(file) {

    if (!waveformCanvas) return;

    const context = waveformCanvas.getContext("2d");

    context.clearRect(
        0,
        0,
        waveformCanvas.width,
        waveformCanvas.height
    );

    let audioContext;

    try {

        audioContext = new AudioContext();

        const buffer = await file.arrayBuffer();

        const decoded = await audioContext.decodeAudioData(buffer);

        const samples = decoded.getChannelData(0);

        const width = waveformCanvas.width;
        const height = waveformCanvas.height;

        const step = Math.ceil(samples.length / width);

        context.beginPath();
        context.lineWidth = 2;
        context.strokeStyle = "#913b5d";

        for (let x = 0; x < width; x++) {

            let min = 1;
            let max = -1;

            for (
                let i = x * step;
                i < Math.min((x + 1) * step, samples.length);
                i++
            ) {

                min = Math.min(min, samples[i]);
                max = Math.max(max, samples[i]);
            }

            context.moveTo(x, (1 + min) * height / 2);
            context.lineTo(x, (1 + max) * height / 2);
        }

        context.stroke();

    } catch (error) {

        console.log("Waveform could not be generated:", error);

    } finally {

        if (audioContext && audioContext.state !== "closed") {
            await audioContext.close();
        }
    }
}


// ========================================
// Analyze audio using Flask and SVM
// ========================================

analyzeBtn.addEventListener("click", async () => {

    if (!selectedFile) {

        alert("Please upload an audio file first.");
        return;
    }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";

    predictionText.textContent = "Processing audio...";
    resultStatus.textContent = "Analyzing";

    alertBox.textContent =
        "Please wait while the AI analyzes the recording.";

    try {

        const formData = new FormData();

        formData.append("audio", selectedFile);

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (!response.ok || result.error) {
            throw new Error(result.error || "Prediction failed");
        }

        // Display prediction
        predictionText.textContent = result.prediction;

        confidenceText.textContent =
            result.confidence + "%";

        circleValue.textContent =
            result.confidence + "%";

        // Update confidence circle
        const degrees = result.confidence * 3.6;

        confidenceCircle.style.background =
            `conic-gradient(#347bb5 ${degrees}deg, #e8eaf0 ${degrees}deg)`;

        // Update confidence bar
        confidenceBar.style.width =
            result.confidence + "%";

        resultStatus.textContent = "Analysis completed";

        // Warning message
        if (isWarning(result.prediction)) {

            alertBox.textContent =
                "Warning category detected. Please verify the recording.";

        } else {

            alertBox.textContent =
                "No warning category was predicted. This does not guarantee safety.";
        }

        // Refresh history and chart
        await loadHistory();

    } catch (error) {

        console.error("Prediction error:", error);

        predictionText.textContent = "Analysis failed";

        resultStatus.textContent = "Error";

        alertBox.textContent = error.message;

    } finally {

        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "✨ Analyze Audio";
    }
});


// ========================================
// Reset current audio
// ========================================

resetBtn.addEventListener("click", () => {

    selectedFile = null;

    if (audioURL) {
        URL.revokeObjectURL(audioURL);
        audioURL = null;
    }

    audioFile.value = "";

    audioPlayer.pause();
    audioPlayer.removeAttribute("src");
    audioPlayer.load();

    audioPreview.hidden = true;

    if (waveformCanvas) {

        const context = waveformCanvas.getContext("2d");

        context.clearRect(
            0,
            0,
            waveformCanvas.width,
            waveformCanvas.height
        );
    }

    predictionText.textContent =
        "Your prediction will appear here.";

    confidenceText.textContent = "--";
    circleValue.textContent = "0%";

    confidenceBar.style.width = "0%";

    confidenceCircle.style.background =
        "conic-gradient(#347bb5 0deg, #e8eaf0 0deg)";

    resultStatus.textContent = "Waiting for audio";

    alertBox.textContent =
        "Upload audio to begin analysis.";
});


// ========================================
// Clear SQLite history
// ========================================

clearHistoryBtn.addEventListener("click", async () => {

    const confirmClear = confirm(
        "Are you sure you want to delete all analysis history?"
    );

    if (!confirmClear) return;

    try {

        const response = await fetch("/history", {
            method: "DELETE"
        });

        if (!response.ok) {
            throw new Error("Unable to clear history");
        }

        await loadHistory();

        alert("Analysis history cleared successfully.");

    } catch (error) {

        alert(error.message);
    }
});


// ========================================
// Load saved history when page opens
// ========================================

document.addEventListener("DOMContentLoaded", () => {
    loadHistory();
});

// Load history immediately
loadHistory();
