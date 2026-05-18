const pages = document.querySelectorAll(".page");

const navButtons = document.querySelectorAll("[data-target]");

const modeTabs = document.querySelectorAll(".tab");

const modePanels = document.querySelectorAll(".mode-panel");

const previewImage =
  document.getElementById("previewImage");

const emptyPreviewText =
  document.getElementById("emptyPreviewText");

const customCaption =
  document.getElementById("customCaption");

const blipCaption =
  document.getElementById("blipCaption");

const analysisText =
  document.getElementById("analysisText");

const fileInput =
  document.getElementById("fileInput");

const randomImageBtn =
  document.getElementById("randomImageBtn");

const urlInput =
  document.getElementById("urlInput");

const loadUrlBtn =
  document.getElementById("loadUrlBtn");

const startCameraBtn =
  document.getElementById("startCameraBtn");

const captureBtn =
  document.getElementById("captureBtn");

const webcamPreview =
  document.getElementById("webcamPreview");

const generateCaptionBtn =
  document.getElementById("generateCaptionBtn");

const searchInput =
  document.getElementById("searchInput");

const searchBtn =
  document.getElementById("searchBtn");

const resultsGrid =
  document.getElementById("resultsGrid");

let currentMode = "dataset";

let webcamStream = null;

let selectedDatasetImageName = "";

let selectedLocalFile = null;

let selectedWebcamDataUrl = "";

/* ================================================= */
/* NAVIGATION */
/* ================================================= */

function navigateTo(pageId) {

  pages.forEach((page) =>
    page.classList.remove("active")
  );

  const target =
    document.getElementById(pageId);

  if (target)
    target.classList.add("active");
}

navButtons.forEach((button) => {

  button.addEventListener(
    "click",
    () =>
      navigateTo(button.dataset.target)
  );
});

/* ================================================= */
/* MODES */
/* ================================================= */

function activateMode(mode) {

  currentMode = mode;

  modeTabs.forEach((tab) =>
    tab.classList.toggle(
      "active",
      tab.dataset.mode === mode
    )
  );

  modePanels.forEach((panel) =>
    panel.classList.toggle(
      "active",
      panel.id === `mode-${mode}`
    )
  );
}

modeTabs.forEach((tab) => {

  tab.addEventListener(
    "click",
    () => activateMode(tab.dataset.mode)
  );
});

/* ================================================= */
/* IMAGE PREVIEW */
/* ================================================= */

function setPreview(src) {

  if (!src) {

    previewImage.style.display = "none";

    previewImage.src = "";

    emptyPreviewText.style.display = "block";

    return;
  }

  previewImage.src = src;

  previewImage.style.display = "block";

  emptyPreviewText.style.display = "none";
}

/* ================================================= */
/* RANDOM DATASET IMAGE */
/* ================================================= */

async function loadRandomDatasetImage() {

  try {

    const response =
      await fetch("/api/random-image");

    const data =
      await response.json();

    if (!response.ok)
      throw new Error(
        data.error ||
        "Failed to get image"
      );

    selectedDatasetImageName =
      data.image_name;

    setPreview(data.image_url);

  } catch (error) {

    customCaption.textContent =
      error.message;
  }
}

randomImageBtn.addEventListener(
  "click",
  loadRandomDatasetImage
);

/* ================================================= */
/* LOCAL FILE */
/* ================================================= */

fileInput.addEventListener(
  "change",
  (e) => {

    const file =
      e.target.files?.[0];

    if (!file) return;

    selectedLocalFile = file;

    const objectUrl =
      URL.createObjectURL(file);

    setPreview(objectUrl);
  }
);

/* ================================================= */
/* URL IMAGE */
/* ================================================= */

loadUrlBtn.addEventListener(
  "click",
  () => {

    const value =
      urlInput.value.trim();

    if (!value) return;

    setPreview(value);
  }
);

/* ================================================= */
/* CAMERA */
/* ================================================= */

startCameraBtn.addEventListener(
  "click",
  async () => {

    try {

      webcamStream =
        await navigator.mediaDevices.getUserMedia({
          video: true
        });

      webcamPreview.srcObject =
        webcamStream;

    } catch (error) {

      customCaption.textContent =
        "Camera access denied.";
    }
  }
);

captureBtn.addEventListener(
  "click",
  () => {

    if (!webcamPreview.srcObject)
      return;

    const canvas =
      document.createElement("canvas");

    canvas.width =
      webcamPreview.videoWidth || 640;

    canvas.height =
      webcamPreview.videoHeight || 480;

    const ctx =
      canvas.getContext("2d");

    ctx.drawImage(
      webcamPreview,
      0,
      0,
      canvas.width,
      canvas.height
    );

    selectedWebcamDataUrl =
      canvas.toDataURL(
        "image/jpeg",
        0.95
      );

    setPreview(
      selectedWebcamDataUrl
    );
  }
);

/* ================================================= */
/* ANALYSIS */
/* ================================================= */

function generateAnalysis(
  customText,
  blipText
) {

  if (
    customText.length >
    blipText.length
  ) {

    return `
      Custom model generated a more detailed caption,
      while BLIP generated a concise semantic description.
    `;
  }

  if (
    blipText.length >
    customText.length
  ) {

    return `
      BLIP generated a more semantically rich caption,
      while the custom model captured the primary scene.
    `;
  }

  return `
    Both models generated captions with similar semantic understanding.
  `;
}

/* ================================================= */
/* CAPTION REQUEST */
/* ================================================= */

async function generateCaptionRequest() {

  try {

    customCaption.innerHTML =
      "Generating caption...";

    blipCaption.innerHTML =
      "Generating caption...";

    analysisText.innerHTML =
      "Analyzing captions...";

    let response;

    /* ============================================= */
    /* DATASET */
    /* ============================================= */

    if (currentMode === "dataset") {

      if (!selectedDatasetImageName)
        await loadRandomDatasetImage();

      response = await fetch(
        "/api/caption",
        {

          method: "POST",

          headers: {
            "Content-Type":
              "application/json"
          },

          body: JSON.stringify({

            mode: "dataset",

            image_name:
              selectedDatasetImageName
          })
        }
      );
    }

    /* ============================================= */
    /* LOCAL */
    /* ============================================= */

    else if (
      currentMode === "local"
    ) {

      if (!selectedLocalFile)
        throw new Error(
          "Please upload image first."
        );

      const form =
        new FormData();

      form.append(
        "mode",
        "local"
      );

      form.append(
        "image",
        selectedLocalFile
      );

      response = await fetch(
        "/api/caption",
        {
          method: "POST",
          body: form
        }
      );
    }

    /* ============================================= */
    /* WEBCAM */
    /* ============================================= */

    else if (
      currentMode === "webcam"
    ) {

      if (!selectedWebcamDataUrl)
        throw new Error(
          "Capture image first."
        );

      response = await fetch(
        "/api/caption",
        {

          method: "POST",

          headers: {
            "Content-Type":
              "application/json"
          },

          body: JSON.stringify({

            mode: "webcam",

            data_url:
              selectedWebcamDataUrl
          })
        }
      );
    }

    /* ============================================= */
    /* URL */
    /* ============================================= */

    else {

      const imageUrl =
        urlInput.value.trim();

      if (!imageUrl)
        throw new Error(
          "Paste valid image URL."
        );

      response = await fetch(
        "/api/caption",
        {

          method: "POST",

          headers: {
            "Content-Type":
              "application/json"
          },

          body: JSON.stringify({

            mode: "url",

            image_url: imageUrl
          })
        }
      );
    }

    const data =
      await response.json();

    if (!response.ok)
      throw new Error(
        data.error ||
        "Caption generation failed"
      );

    customCaption.innerHTML =
      data.custom_caption ||
      "No caption";

    blipCaption.innerHTML =
      data.blip_caption ||
      "No caption";

    analysisText.innerHTML =
      generateAnalysis(
        data.custom_caption,
        data.blip_caption
      );

  } catch (error) {

    customCaption.innerHTML =
      error.message;

    blipCaption.innerHTML =
      "-";

    analysisText.innerHTML =
      "-";
  }
}

generateCaptionBtn.addEventListener(
  "click",
  generateCaptionRequest
);

/* ================================================= */
/* SEARCH RESULTS */
/* ================================================= */

function renderResults(items) {

  if (!items.length) {

    resultsGrid.innerHTML =
      `<p class="helper">
        No results found.
      </p>`;

    return;
  }

  resultsGrid.innerHTML =
    items.map(
      (item) => `

      <article class="result-card">

        <img
          src="${item.src}"
          alt="${item.label}"
        >

        <div class="result-meta">

          <p>${item.label}</p>

          <span>
            Similarity:
            ${item.score}
          </span>

        </div>

      </article>
    `
    ).join("");
}

/* ================================================= */
/* SEARCH */
/* ================================================= */

async function searchImages() {

  const query =
    searchInput.value.trim();

  if (!query) {

    resultsGrid.innerHTML =
      `<p class="helper">
        Type query first.
      </p>`;

    return;
  }

  resultsGrid.innerHTML =
    `<p class="helper">
      Searching...
    </p>`;

  try {

    const response =
      await fetch(
        `/api/search?q=${encodeURIComponent(query)}&top_k=8`
      );

    const data =
      await response.json();

    if (!response.ok)
      throw new Error(
        data.error ||
        "Search failed"
      );

    renderResults(
      data.results || []
    );

  } catch (error) {

    resultsGrid.innerHTML =
      `<p class="helper">
        ${error.message}
      </p>`;
  }
}

searchBtn.addEventListener(
  "click",
  searchImages
);

searchInput.addEventListener(
  "keydown",
  (e) => {

    if (e.key === "Enter")
      searchImages();
  }
);

resultsGrid.innerHTML =
  `<p class="helper">
    Type a query and search images.
  </p>`;