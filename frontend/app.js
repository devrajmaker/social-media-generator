const loginBtn = document.getElementById("loginBtn");
const logoutBtn = document.getElementById("logoutBtn");
const authStatus = document.getElementById("authStatus");

const generateForm = document.getElementById("generateForm");
const generateBtn = document.getElementById("generateBtn");
const imageInput = document.getElementById("imageInput");
const imagePreviewWrapper = document.getElementById("imagePreviewWrapper");
const imagePreview = document.getElementById("imagePreview");

const statusBox = document.getElementById("statusBox");
const emptyState = document.getElementById("emptyState");
const resultBox = document.getElementById("resultBox");

const generatedImage = document.getElementById("generatedImage");
const finalPost = document.getElementById("finalPost");
const initialPost = document.getElementById("initialPost");
const similarPosts = document.getElementById("similarPosts");
const analysis = document.getElementById("analysis");
const recommendations = document.getElementById("recommendations");
const refinedPrompt = document.getElementById("refinedPrompt");

const requestId = document.getElementById("requestId");
const generatedImageS3 = document.getElementById("generatedImageS3");
const metadataS3 = document.getElementById("metadataS3");
const kbSourceS3 = document.getElementById("kbSourceS3");

const STORAGE_KEYS = {
  idToken: "smcg_id_token",
  accessToken: "smcg_access_token",
  refreshToken: "smcg_refresh_token",
  pkceVerifier: "smcg_pkce_verifier",
  authState: "smcg_auth_state"
};

function showStatus(message, type = "info") {
  statusBox.textContent = message;
  statusBox.classList.remove("hidden", "error", "success");

  if (type === "error") {
    statusBox.classList.add("error");
  }

  if (type === "success") {
    statusBox.classList.add("success");
  }
}

function hideStatus() {
  statusBox.classList.add("hidden");
  statusBox.textContent = "";
  statusBox.classList.remove("error", "success");
}

function base64UrlEncode(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  let binary = "";

  bytes.forEach((byte) => {
    binary += String.fromCharCode(byte);
  });

  return btoa(binary)
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
}

function generateRandomString(length = 64) {
  const charset = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";
  const randomValues = new Uint8Array(length);
  crypto.getRandomValues(randomValues);

  return Array.from(randomValues)
    .map((value) => charset[value % charset.length])
    .join("");
}

async function sha256(text) {
  const encoder = new TextEncoder();
  const data = encoder.encode(text);
  return crypto.subtle.digest("SHA-256", data);
}

async function generatePkceChallenge(verifier) {
  const hashed = await sha256(verifier);
  return base64UrlEncode(hashed);
}

function buildQueryString(params) {
  return new URLSearchParams(params).toString();
}

async function login() {
  const verifier = generateRandomString(96);
  const challenge = await generatePkceChallenge(verifier);
  const state = generateRandomString(32);

  localStorage.setItem(STORAGE_KEYS.pkceVerifier, verifier);
  localStorage.setItem(STORAGE_KEYS.authState, state);

  const authorizeUrl = `${CONFIG.COGNITO_DOMAIN}/oauth2/authorize?${buildQueryString({
    client_id: CONFIG.COGNITO_CLIENT_ID,
    response_type: "code",
    scope: CONFIG.COGNITO_SCOPES,
    redirect_uri: CONFIG.COGNITO_REDIRECT_URI,
    state,
    code_challenge_method: "S256",
    code_challenge: challenge
  })}`;

  window.location.href = authorizeUrl;
}

function logout() {
  localStorage.removeItem(STORAGE_KEYS.idToken);
  localStorage.removeItem(STORAGE_KEYS.accessToken);
  localStorage.removeItem(STORAGE_KEYS.refreshToken);
  localStorage.removeItem(STORAGE_KEYS.pkceVerifier);
  localStorage.removeItem(STORAGE_KEYS.authState);

  const logoutUrl = `${CONFIG.COGNITO_DOMAIN}/logout?${buildQueryString({
    client_id: CONFIG.COGNITO_CLIENT_ID,
    logout_uri: CONFIG.COGNITO_LOGOUT_URI
  })}`;

  window.location.href = logoutUrl;
}

async function exchangeCodeForTokens(code) {
  const verifier = localStorage.getItem(STORAGE_KEYS.pkceVerifier);

  if (!verifier) {
    throw new Error("Missing PKCE verifier. Please login again.");
  }

  const tokenUrl = `${CONFIG.COGNITO_DOMAIN}/oauth2/token`;

  const body = new URLSearchParams({
    grant_type: "authorization_code",
    client_id: CONFIG.COGNITO_CLIENT_ID,
    code,
    redirect_uri: CONFIG.COGNITO_REDIRECT_URI,
    code_verifier: verifier
  });

  const response = await fetch(tokenUrl, {
    method: "POST",
    headers: {
      "Content-Type": "application/x-www-form-urlencoded"
    },
    body
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error_description || data.error || "Failed to exchange code for tokens.");
  }

  localStorage.setItem(STORAGE_KEYS.idToken, data.id_token);
  localStorage.setItem(STORAGE_KEYS.accessToken, data.access_token);

  if (data.refresh_token) {
    localStorage.setItem(STORAGE_KEYS.refreshToken, data.refresh_token);
  }

  localStorage.removeItem(STORAGE_KEYS.pkceVerifier);
  localStorage.removeItem(STORAGE_KEYS.authState);

  window.history.replaceState({}, document.title, window.location.pathname);
}

function parseJwt(token) {
  try {
    const payload = token.split(".")[1];
    const decoded = atob(payload.replace(/-/g, "+").replace(/_/g, "/"));
    return JSON.parse(decoded);
  } catch (error) {
    return null;
  }
}

function getIdToken() {
  return localStorage.getItem(STORAGE_KEYS.idToken);
}

function isTokenValid(token) {
  const payload = parseJwt(token);

  if (!payload || !payload.exp) {
    return false;
  }

  const nowInSeconds = Math.floor(Date.now() / 1000);
  return payload.exp > nowInSeconds + 30;
}

function updateAuthUi() {
  const token = getIdToken();

  if (token && isTokenValid(token)) {
    const payload = parseJwt(token);
    const email = payload?.email || "logged-in user";

    authStatus.textContent = `Logged in as ${email}`;
    loginBtn.classList.add("hidden");
    logoutBtn.classList.remove("hidden");
    generateBtn.disabled = false;
  } else {
    authStatus.textContent = "Not logged in. Login is required to generate content.";
    loginBtn.classList.remove("hidden");
    logoutBtn.classList.add("hidden");
    generateBtn.disabled = true;
  }
}

async function handleAuthRedirect() {
  const url = new URL(window.location.href);
  const code = url.searchParams.get("code");
  const state = url.searchParams.get("state");
  const error = url.searchParams.get("error");

  if (error) {
    showStatus(`Login error: ${error}`, "error");
    window.history.replaceState({}, document.title, window.location.pathname);
    return;
  }

  if (!code) {
    return;
  }

  const expectedState = localStorage.getItem(STORAGE_KEYS.authState);

  if (!expectedState || expectedState !== state) {
    showStatus("Login state mismatch. Please login again.", "error");
    return;
  }

  showStatus("Completing login...", "info");

  try {
    await exchangeCodeForTokens(code);
    showStatus("Login successful.", "success");
  } catch (error) {
    showStatus(error.message, "error");
  }
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();

    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Failed to read image file."));

    reader.readAsDataURL(file);
  });
}

function validateImageFile(file) {
  if (!file) {
    throw new Error("Please upload a product image.");
  }

  const allowedTypes = ["image/png", "image/jpeg", "image/webp"];

  if (!allowedTypes.includes(file.type)) {
    throw new Error("Only PNG, JPG, JPEG, and WEBP images are supported.");
  }

  const maxSizeMb = 5;
  const maxBytes = maxSizeMb * 1024 * 1024;

  if (file.size > maxBytes) {
    throw new Error(`Image is too large. Please upload an image under ${maxSizeMb} MB.`);
  }
}

async function handleImagePreview() {
  const file = imageInput.files[0];

  if (!file) {
    imagePreviewWrapper.classList.add("hidden");
    imagePreview.src = "";
    return;
  }

  try {
    validateImageFile(file);
    const dataUrl = await readFileAsDataUrl(file);
    imagePreview.src = dataUrl;
    imagePreviewWrapper.classList.remove("hidden");
  } catch (error) {
    imageInput.value = "";
    imagePreviewWrapper.classList.add("hidden");
    showStatus(error.message, "error");
  }
}

function getFormPayload(imageBase64) {
  return {
    image_base64: imageBase64,
    product_name: document.getElementById("productName").value.trim(),
    brand: document.getElementById("brand").value,
    scene: document.getElementById("scene").value.trim(),
    style: document.getElementById("style").value,
    position: document.getElementById("position").value
  };
}

function validateFormPayload(payload) {
  const requiredFields = [
    "image_base64",
    "product_name",
    "brand",
    "scene",
    "style",
    "position"
  ];

  const missing = requiredFields.filter((field) => !payload[field]);

  if (missing.length > 0) {
    throw new Error(`Missing required fields: ${missing.join(", ")}`);
  }
}

function displayResult(data) {
  emptyState.classList.add("hidden");
  resultBox.classList.remove("hidden");

  generatedImage.src = data.generated_image_url || "";
  finalPost.textContent = data.final_post || "";
  initialPost.textContent = data.initial_post || "";
  similarPosts.textContent = data.similar_posts || "";
  analysis.textContent = data.analysis || "";
  recommendations.textContent = data.recommendations || "";
  refinedPrompt.textContent = data.refined_nova_prompt || "";

  requestId.textContent = data.request_id || "";
  generatedImageS3.textContent = data.generated_image_s3 || "";
  metadataS3.textContent = data.metadata_s3 || "";
  kbSourceS3.textContent = data.kb_source_s3 || "";
}

async function generateContent(event) {
  event.preventDefault();

  const token = getIdToken();

  if (!token || !isTokenValid(token)) {
    updateAuthUi();
    showStatus("Please login before generating content.", "error");
    return;
  }

  const file = imageInput.files[0];

  try {
    validateImageFile(file);
  } catch (error) {
    showStatus(error.message, "error");
    return;
  }

  generateBtn.disabled = true;
  hideStatus();
  showStatus(
    "Generating content...\n\nThis may take time because Lambda calls Claude, Nova Canvas, Knowledge Base, and S3.",
    "info"
  );

  try {
    const imageBase64 = await readFileAsDataUrl(file);
    const payload = getFormPayload(imageBase64);

    validateFormPayload(payload);

    const response = await fetch(`${CONFIG.API_URL}/generate`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${token}`
      },
      body: JSON.stringify(payload)
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      if (response.status === 401 || response.status === 403) {
        throw new Error("Unauthorized. Please login again.");
      }

      throw new Error(data.error || data.message || `Request failed with status ${response.status}`);
    }

    displayResult(data);
    showStatus("Content generated successfully.", "success");
  } catch (error) {
    showStatus(error.message, "error");
  } finally {
    updateAuthUi();
  }
}

loginBtn.addEventListener("click", login);
logoutBtn.addEventListener("click", logout);
imageInput.addEventListener("change", handleImagePreview);
generateForm.addEventListener("submit", generateContent);

(async function init() {
  await handleAuthRedirect();
  updateAuthUi();
})();