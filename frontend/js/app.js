
const API = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);

function showMessage(message, type = "info") {
    const box = $("message");
    box.className = `alert alert-${type}`;
    box.textContent = message;
}

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[char]);
}

// ---------------- GALLERY ----------------

async function loadGallery() {
    try {
        const response = await fetch(`${API}/gallery`);
        if (!response.ok) throw new Error("Could not load gallery");

        const data = await response.json();
        const people = data.people || [];

        $("galleryList").innerHTML = people.length
            ? people.map(person => `
                <div class="gallery-person">
                    <span>👤 ${escapeHTML(person.name)}</span>
                </div>
              `).join("")
            : "<p>No enrolled people yet.</p>";

    } catch (error) {
        $("galleryList").textContent = "Gallery unavailable. Check backend.";
    }
}

$("refreshGalleryBtn").addEventListener("click", loadGallery);

// ---------------- IMAGE RECOGNITION ----------------

$("recognitionFile").addEventListener("change", () => {
    const file = $("recognitionFile").files[0];
    if (!file) return;

    $("previewImage").src = URL.createObjectURL(file);
    $("previewImage").classList.remove("d-none");
    $("resultCanvas").classList.add("d-none");
    $("recognitionResults").innerHTML = "";
});

$("recognizeBtn").addEventListener("click", async () => {
    const file = $("recognitionFile").files[0];

    if (!file) {
        showMessage("Please select an image first.", "warning");
        return;
    }

    const button = $("recognizeBtn");
    button.disabled = true;
    button.textContent = "Recognizing...";

    try {
        const form = new FormData();
        form.append("file", file);

        const response = await fetch(`${API}/recognize`, {
            method: "POST",
            body: form
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Recognition failed");
        }

        displayRecognition(data);

        showMessage("Recognition completed.", "success");

    } catch (error) {
        showMessage(error.message, "danger");
    } finally {
        button.disabled = false;
        button.textContent = "Recognize Face";
    }
});

function displayRecognition(data) {
    const image = $("previewImage");
    const canvas = $("resultCanvas");
    const ctx = canvas.getContext("2d");

    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;

    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);

    let html = "";

    (data.results || []).forEach(result => {
        const box = result.box;
        const unknown = result.name === "Unknown";

        ctx.strokeStyle = unknown ? "#ff9900" : "#00cc66";
        ctx.lineWidth = Math.max(3, canvas.width / 250);
        ctx.strokeRect(box.x, box.y, box.width, box.height);

        ctx.font = `${Math.max(16, canvas.width / 35)}px Arial`;
        ctx.fillStyle = unknown ? "#ff9900" : "#00cc66";
        ctx.fillText(result.name, box.x, Math.max(20, box.y - 8));

        html += `
            <div class="result-card ${unknown ? "unknown" : ""}">
                <p><strong>Identity:</strong> ${escapeHTML(result.name)}</p>
                <p><strong>Distance:</strong> ${result.distance ?? "N/A"}</p>
            </div>
        `;
    });

    if (!html) {
        html = "<p>No faces detected in this image.</p>";
    }

    html += `<p class="mt-2 text-muted">
        Faces detected: ${data.faces_detected} |
        Latency: ${data.latency_ms} ms
    </p>`;

    $("recognitionResults").innerHTML = html;

    canvas.classList.remove("d-none");
    image.classList.add("d-none");
}

// ---------------- ENROLLMENT ----------------

$("enrollBtn").addEventListener("click", async () => {
    const name = $("personName").value.trim();
    const files = $("enrollmentFiles").files;

    if (!name || files.length === 0) {
        showMessage("Enter a name and select at least one image.", "warning");
        return;
    }

    const button = $("enrollBtn");
    button.disabled = true;
    button.textContent = "Enrolling...";

    try {
        const form = new FormData();
        form.append("name", name);

        for (const file of files) {
            form.append("files", file);
        }

        const response = await fetch(`${API}/enroll`, {
            method: "POST",
            body: form
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Enrollment failed");
        }

        $("enrollmentResults").innerHTML = `
            <div class="result-card">
                <strong>${escapeHTML(data.message)}</strong>
                <p>Person: ${escapeHTML(data.name)}</p>
                <p>Images used: ${data.images_used}</p>
            </div>
        `;

        showMessage("Person enrolled successfully.", "success");
        $("personName").value = "";
        $("enrollmentFiles").value = "";
        await loadGallery();

    } catch (error) {
        showMessage(error.message, "danger");
    } finally {
        button.disabled = false;
        button.textContent = "Enroll Person";
    }
});

// ---------------- WEBCAM ----------------

let cameraStream = null;
let webcamTimer = null;
let webcamBusy = false;

$("startCameraBtn").addEventListener("click", async () => {
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false
        });

        $("webcam").srcObject = cameraStream;

        clearInterval(webcamTimer);

        webcamTimer = setInterval(captureWebcamFrame, 1500);

        showMessage("Webcam started.", "success");

    } catch (error) {
        showMessage("Camera access failed: " + error.message, "danger");
    }
});

async function captureWebcamFrame() {
    if (webcamBusy || !$("webcam").videoWidth) return;

    webcamBusy = true;

    try {
        const video = $("webcam");
        const canvas = $("webcamCanvas");
        const ctx = canvas.getContext("2d");

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        ctx.drawImage(video, 0, 0);

        const blob = await new Promise(resolve =>
            canvas.toBlob(resolve, "image/jpeg")
        );

        const form = new FormData();
        form.append("file", blob, "webcam.jpg");

        const response = await fetch(`${API}/recognize`, {
            method: "POST",
            body: form
        });

        if (!response.ok) throw new Error("Webcam recognition failed");

        const data = await response.json();

        $("webcamResults").innerHTML = (data.results || []).map(result => `
            <div class="result-card">
                <strong>${escapeHTML(result.name)}</strong>
                <p>Distance: ${result.distance ?? "N/A"}</p>
            </div>
        `).join("") || "<p>No faces detected.</p>";

    } catch (error) {
        $("webcamResults").textContent = error.message;
    } finally {
        webcamBusy = false;
    }
}

$("stopCameraBtn").addEventListener("click", () => {
    clearInterval(webcamTimer);
    webcamTimer = null;

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    $("webcam").srcObject = null;
    $("webcamResults").innerHTML = "";
});

// ---------------- VIDEO ----------------

$("processVideoBtn").addEventListener("click", async () => {
    const file = $("videoFile").files[0];

    if (!file) {
        showMessage("Please select a video.", "warning");
        return;
    }

    const button = $("processVideoBtn");
    button.disabled = true;
    button.textContent = "Processing video...";

    try {
        const form = new FormData();
        form.append("file", file);

        const response = await fetch(`${API}/process-video`, {
            method: "POST",
            body: form
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Video processing failed");
        }

        $("videoResults").innerHTML = `
            <div class="result-card">
                <strong>Video processed successfully.</strong>
                <p>Processed video:</p>
                <video controls>
                    <source src="${API}${data.video_url}" type="video/mp4">
                </video>
            </div>
        `;

        showMessage("Video processing completed.", "success");

    } catch (error) {
        showMessage(error.message, "danger");
    } finally {
        button.disabled = false;
        button.textContent = "Process Video";
    }
});

// ---------------- INITIALIZATION ----------------

loadGallery();
