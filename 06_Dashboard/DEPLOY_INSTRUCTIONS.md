# How to Deploy This Dashboard to Hugging Face Spaces (Step-by-Step Guide)

This guide walks you through deploying the **Medical Waste Gasification Dashboard** to a free public URL on **Hugging Face Spaces**. No prior Hugging Face experience or paid subscription is required.

---

### Step 1: Create a Free Hugging Face Account
1. Open your web browser and go to [https://huggingface.co/join](https://huggingface.co/join).
2. Sign up with your email address and choose a username and password.
3. Verify your email address by clicking the link sent to your inbox.

---

### Step 2: Create a New Space
1. Once logged in, click your profile icon in the top-right corner and select **New Space** (or navigate directly to [https://huggingface.co/new-space](https://huggingface.co/new-space)).
2. Fill in the Space details:
   - **Space Name:** e.g., `medical-waste-gasification` (or any name you prefer).
   - **License:** Open Source license (e.g., `mit` or `apache-2.0`).
   - **Select the Space SDK:** Choose **Gradio** (very important).
   - **Space Hardware:** Select the default **Free CPU Basic (2 vCPU, 16 GB RAM)**.
   - **Privacy:** Choose **Public** so anyone with the link can use it.
3. Click the **Create Space** button at the bottom of the page.

---

### Step 3: Upload the Dashboard Files
You can upload the files directly via the Hugging Face web interface:

1. On your new Space page, click the **Files** tab (next to "App").
2. Click the **Add file** dropdown button and choose **Upload files**.
3. Upload the following files from your local `06_Dashboard/` directory:
   - `app.py`
   - `requirements.txt`
   - `README.md` (contains the required YAML configuration header)
4. Also upload the subfolder:
   - `model/rf_surrogate_model.joblib` (Inside the `model/` folder)
5. Under **Commit changes to main**, type `Initial dashboard release` and click **Commit changes to main**.

*(Alternative for Git users)*:
```bash
git clone https://huggingface.co/spaces/<your-username>/<space-name>
cd <space-name>
# Copy all contents of 06_Dashboard/ into this folder
git add .
git commit -m "Initial dashboard deployment"
git push
```

---

### Step 4: Verify the Build & Launch
1. Hugging Face Spaces will automatically detect `requirements.txt` and start building your container (takes about 1–2 minutes).
2. Click the **App** tab to monitor the build status.
3. When the status changes from **Building** to **Running**, your interactive Gradio dashboard will appear live.

---

### Public Share Link
Once built, your public link will be:
$$\text{https://huggingface.co/spaces/<your-username>/<space-name>}$$

Share this link with anyone — no login or account is required for them to view and use the dashboard.
