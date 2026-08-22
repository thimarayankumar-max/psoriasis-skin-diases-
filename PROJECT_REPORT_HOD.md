# PROJECT REPORT: DermaAI - AI-Based Skin Disease Detection and Teleconsultation Platform
**Submitted for Academic Review & Evaluation (HOD Review)**

---

## 1. Project Title
**DermaAI: AI-Based Skin Disease Detection and Teleconsultation Platform**

---

## 2. Problem Statement
Dermatological disorders, such as Psoriasis, eczema, and other chronic lesions, affect hundreds of millions of people globally. However, patients face significant barriers to early and accurate diagnosis, including:
1. **Shortage of Certified Dermatologists:** Long wait times and high patient-to-specialist ratios, particularly in suburban and rural areas.
2. **Delayed Diagnosis & Misinterpretation:** Non-specialist visual triage often confuses chronic autoimmune conditions (like Psoriasis) with benign rashes or fungal infections, leading to incorrect self-treatment.
3. **Fragmented Care:** Patients usually have to use separate channels for preliminary assessment, doctor consultations, appointment booking, medical history tracking, and prescription management.

There is a critical need for an integrated, secure web platform that leverages Deep Learning for instantaneous preliminary skin lesion screening and seamlessly connects patients with verified dermatologists for teleconsultations and digital prescriptions.

---

## 3. Existing System
In existing healthcare setups:
- Patients must visit outpatient clinics in person, leading to scheduling delays and travel expenses.
- Traditional telemedicine apps offer general teleconsultations but lack integrated computer-vision diagnostic triage tools tailored for dermatology.
- Standalone AI research models exist in isolated Jupyter notebooks or research papers without an accessible web interface, role-based workflows, appointment pipelines, or clinical prescription generation.
- **Key Drawbacks:** High latency in seeking medical opinions, lack of automated image preprocessing, absence of integrated confidence thresholds, and no unified historical record of lesion progression.

---

## 4. Proposed System
The proposed system, **DermaAI**, is an end-to-end full-stack web application with an integrated PyTorch Deep Learning inference engine:
- **Instant AI Skin Lesion Screening:** Users upload dermal lesion photos to receive real-time classification (e.g., Normal Skin vs. Psoriasis) powered by a fine-tuned **EfficientNet-B0** convolutional neural network.
- **Clinical Profiles & Confidence Warnings:** Generates confidence percentages, class probabilities, symptom descriptions, causes, prevention advice, risk levels, and automated disclaimers when confidence falls below 70%.
- **Role-Based Teleconsultation Ecosystem:**
  - **Patients:** Can upload images, view AI diagnostic reports, search verified dermatologists by specialty, book consultations, attach scan reports, and download digital prescriptions.
  - **Doctors:** Manage appointments, review patient skin scans and medical history, conduct teleconsultation sessions, and generate digital multi-item prescriptions.
  - **Admins:** Oversee user accounts, verify and approve doctor credentials, audit uploaded scans, and broadcast announcements.

---

## 5. Project Objective
1. Develop and fine-tune a high-accuracy Deep Learning image classification model (**EfficientNet-B0**) for skin disease detection.
2. Build an automated preprocessing pipeline that standardizes image resolutions (224x224), eliminates duplicates using MD5 hashing, and normalizes RGB channels using ImageNet statistics.
3. Implement a multi-tier web application using **Flask** and **SQLAlchemy** with support for **SQLite** and **MySQL**.
4. Enforce strict **Role-Based Access Control (RBAC)** across three distinct portals: Patient, Doctor, and Admin.
5. Create a teleconsultation workflow linking diagnostic scans, doctor scheduling, and digital prescription issuance.
6. Provide an intuitive, responsive user interface with dark/light mode support and clinical print-ready PDF reports.

---

## 6. Project Scope
- **Target Users:** General patients seeking skin evaluation, licensed dermatologists offering remote consultations, and hospital/system administrators.
- **Functional Scope:**
  - Image acquisition, format validation, and secure disk storage.
  - Neural inference via PyTorch with deterministic preprocessing.
  - Doctor search with specialization and name filters.
  - Appointment scheduling, status tracking (Pending → Approved → Completed / Cancelled).
  - Multi-line digital prescription authoring and printable PDF views.
  - Admin governance and doctor credential approvals.
- **Out of Scope (Current Release):** Direct biometric hardware dermatoscope integration; real-time audio/video streaming server (WebRTC signaling server is currently a high-fidelity interface mockup); automated credit card gateway settlement (simulated payment flow).

---

## 7. Main Features

| Feature Area | Implemented Capabilities in Codebase |
| :--- | :--- |
| **AI Disease Classifier** | Pretrained **EfficientNet-B0** classifier, transfer learning classifier head with Dropout (0.3), AdamW optimizer, ImageNet normalization. |
| **Confidence & Safety Guardrails** | Flags scans with confidence $<70\%$ with clinical review warnings; mandatory educational medical disclaimer banner. |
| **Authentication & RBAC** | Secure password hashing (`pbkdf2:sha256`), session management, `@login_required` and `@role_required('patient', 'doctor', 'admin')` route protection. |
| **Patient Portal** | Drag-and-drop file upload with 5MB cap, instant AI scan results, historical predictions archive, appointment booking, medical history log, profile management. |
| **Doctor Portal** | Doctor onboarding (pending Admin review), dashboard with today's/pending appointments, patient medical history inspector, interactive dynamic prescription builder. |
| **Admin Portal** | System overview KPIs, doctor approval/rejection gate, user deletion, appointment logs, scan repository audit, platform announcement publisher. |
| **Teleconsultation Suite** | Dedicated consultation rooms for video interface, secure chat consultation room, payment confirmation module, and formal prescription view with print/PDF styling. |
| **Notification Engine** | In-app notification alerts for appointment status transitions (Pending, Approved, Completed, Cancelled). |

---

## 8. Complete System Workflow

```
[Patient / User]
       │
       ▼
 1. Register / Login (RBAC)
       │
       ▼
 2. Upload Skin Image (JPG/PNG <= 5MB)
       │
       ▼
 3. [Flask Server: save_uploaded_file()] ───> Stored in static/uploads/
       │
       ▼
 4. [AI Predictor: get_predictor()]
    ├─ Standardize RGB & Resize (224x224)
    ├─ Normalize (ImageNet Mean & Std)
    └─ Forward Pass through EfficientNet-B0
       │
       ▼
 5. Output Prediction + Confidence Score + Clinical Guidance
    (If Confidence < 70% ──> Display Warning Notice)
       │
       ▼
 6. Save Record to Database (prediction_history & uploaded_images)
       │
       ▼
 7. Patient Books Doctor Appointment (Attaches AI Scan ID)
       │
       ▼
 8. Notification Dispatched to Doctor
       │
       ▼
 9. Doctor Reviews Scan & Approves Appointment
       │
       ▼
10. Teleconsultation Session (Chat / Video Interface)
       │
       ▼
11. Doctor Issues Structured Digital Prescription
       │
       ▼
12. Patient Downloads / Prints Official Prescription PDF
```

---

## 9. Project Modules & Directory Layout

```
c:/AI based skin diases detction and teleconsultatiobn platform/
├── app.py                     # Application Factory & server initialization
├── config.py                  # Database, upload limits, secret keys configuration
├── requirements.txt           # Python dependency specifications
├── train_model.py             # End-to-end dataset prep, training & evaluation pipeline
├── database/
│   ├── schema.sql             # Relational MySQL DDL schema (10 tables)
│   ├── seed_data.py           # Database demo seeder (Admin, Doctors, Patients)
│   └── skin_disease.db        # SQLite development database
├── models/                    # SQLAlchemy ORM Models & metadata
│   ├── __init__.py            # DB instance & model exports
│   ├── user.py                # User authentication & credentials
│   ├── doctor.py              # Doctor credentials, fees & approval status
│   ├── patient.py             # Patient demographics, blood group & allergies
│   ├── image.py               # Uploaded image records
│   ├── prediction.py          # AI diagnostic output & clinical knowledge
│   ├── appointment.py         # Appointment booking & status tracking
│   ├── prescription.py        # Structured medications & instructions
│   ├── notification.py        # In-app user notifications
│   ├── medical_history.py     # Patient chronic history & treatments
│   ├── announcement.py        # Broadcast announcements
│   ├── skin_classifier.pth    # Trained PyTorch EfficientNet-B0 weights (~16.3MB)
│   └── class_mapping.json     # Class labels, normalization params & test metrics
├── routes/                    # Modular Flask Blueprints
│   ├── main_routes.py         # Landing page, about, contact form
│   ├── auth_routes.py         # Register, login, logout, password recovery
│   ├── patient_routes.py      # Upload, scan results, history, dashboard, profile
│   ├── doctor_routes.py       # Doctor dashboard, approvals, prescription form
│   ├── admin_routes.py        # Admin console, doctor approvals, system audits
│   ├── appointment_routes.py  # Doctor search, slot booking, cancellations
│   ├── predict_routes.py      # RESTful AI inference API (/predict)
│   └── teleconsultation_routes.py # Video room, chat room, payment, prescription view
├── utils/                     # Core Business Logic & Helpers
│   ├── predictor.py           # Singleton AI inference engine & clinical profiles
│   ├── helpers.py             # Disease knowledge base fallback dictionary
│   ├── security.py            # Route decorators (@login_required, @role_required)
│   └── upload.py              # Secure filename generation & format validators
├── templates/                 # Jinja2 HTML5 Templates
│   ├── base.html              # Core layout shell & asset imports
│   ├── index.html             # Landing page with hero, doctor showcase & stats
│   ├── components/            # Reusable navbar, footer & flash alert components
│   ├── auth/                  # Login, registration, email verify, password reset
│   ├── patient/               # Upload, scan result, appointments, history, settings
│   ├── doctor/                # Appointments dashboard, patient details, prescription
│   ├── admin/                 # Admin KPI console, doctor verification, scans audit
│   └── teleconsultation/      # Video room, chat room, payment, official prescription
└── static/                    # Frontend Assets
    ├── css/style.css          # Custom styling, dark/light theme, glassmorphism
    ├── js/main.js             # Theme switcher & alert dismissals
    ├── js/upload.js           # Drag-and-drop file upload, preview & client validation
    ├── js/dashboard.js        # Dynamic prescription table line adder & live search
    └── uploads/               # Server-side uploaded user images
```

---

## 10. Frontend Technologies
- **HTML5 & Semantic Markup:** Clean, accessible page structures across all user portals.
- **CSS3 & Custom Design System:** Written in `static/css/style.css` featuring:
  - Glassmorphism styling (`glass-card` with backdrop blur).
  - Modern medical color palette: Deep Slate (`#0f172a`), Medical Cyan (`#06b6d4`), Pure White (`#ffffff`), and Emerald Accent (`#10b981`).
  - Dark Mode and Light Mode toggle persisted in `localStorage`.
  - Print-specific CSS media queries (`@media print`) for official prescription PDF generation.
- **Bootstrap 5 (v5.3.2 CDN):** Grid system, flexbox layout, modals, badges, and responsive tables.
- **FontAwesome 6 (v6.4.2 CDN):** Medical and UI iconography.
- **JavaScript (Vanilla ES6+):**
  - `upload.js`: Client-side MIME validation, 5MB file-size checks, FileReader live image preview, and animated upload progress.
  - `dashboard.js`: Dynamic line addition/removal for prescription medicines; real-time client table search filtering.
  - `main.js`: Dark theme switching and automatic flash alert dismissal (5-second timeout).
- **Template Engine:** Jinja2 with template inheritance, custom context processors (`unread_notifications`, `current_year`), and role-scoped condition rendering.

---

## 11. Backend Technologies
- **Programming Language:** Python (v3.10+)
- **Web Framework:** **Flask (v3.0.0+)** using the Application Factory Pattern (`create_app()`).
- **Architectural Pattern:** Modular Blueprint Architecture (8 isolated Blueprints: `main`, `auth`, `patient`, `doctor`, `admin`, `appointment`, `predict`, `teleconsultation`).
- **ORM / Database Layer:** **Flask-SQLAlchemy (v3.1.1+)** managing object mapping and database transactions.
- **Security & Cryptography:** **Werkzeug (v3.0.1+)** security utilities for salted SHA-256 password hashing (`generate_password_hash`, `check_password_hash`).
- **Environment Management:** `python-dotenv` for externalized environment configuration.

---

## 12. Database Technology
- **Primary Development Database:** **SQLite 3** (`database/skin_disease.db`), automatically created via `db.create_all()`.
- **Production Relational Database:** **MySQL** compatible schema via **PyMySQL (v1.1.0+)**; full DDL schema defined in `database/schema.sql`.
- **Configuration Switch:** Dynamic URI selection in `config.py` supporting seamless toggling via `USE_MYSQL` environment variable.
- **Cascade Deletions & Foreign Keys:** Enforced referential integrity across users, profiles, appointments, images, and prescriptions.

---

## 13. AI/ML Technologies and Models

```
                  ┌─────────────────────────────────────────┐
                  │ Input Skin Image (224x224x3 RGB Tensor) │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
       ┌───────────────────────────────────────────────────────────────┐
       │     EfficientNet-B0 Backbone (ImageNet Pretrained Weights)    │
       │     - Compound Scaled MBConv Feature Extraction Stages        │
       │     - Adaptive Average Pooling 2D (1x1)                       │
       └───────────────────────────────┬───────────────────────────────┘
                                       │ (1280-dim Dense Feature Vector)
                                       ▼
       ┌───────────────────────────────────────────────────────────────┐
       │                 Custom Classifier Head                        │
       │                 - Dropout Layer (p = 0.30)                    │
       │                 - Linear Layer (1280 ──> 2 Output Neurons)     │
       └───────────────────────────────┬───────────────────────────────┘
                                       │
                                       ▼
                      ┌─────────────────────────────────┐
                      │ Softmax Activation / Logits     │
                      │ [NORMAL_SKIN (0), PSORIASIS (1)]│
                      └─────────────────────────────────┘
```

- **Frameworks:** **PyTorch (v2.0.0+)**, **Torchvision (v0.15.0+)**, **Scikit-Learn (v1.3.0+)**, **Pillow (v10.1.0+)**, **NumPy (v1.24.0+)**.
- **Model Architecture:** **EfficientNet-B0** (Transfer Learning).
  - *Backbone:* Pretrained weights from ImageNet (`models.EfficientNet_B0_Weights.DEFAULT`).
  - *Feature Dim:* $1,280$ output dimensions from adaptive average pooling.
  - *Classifier Head:* `nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features=1280, out_features=2))`.
- **Target Classes:** Binary Classification:
  1. `NORMAL_SKIN` (Index 0)
  2. `PSORIASIS` (Index 1)
- **Model Storage:** `models/skin_classifier.pth` (~16.3 MB) containing full model state dictionary, class indices, normalization parameters, and test performance metrics.

---

## 14. Dataset Details
- **Classes:** `NORMAL_SKIN` and `PSORIASIS`.
- **Deduplication:** MD5 checksum verification per image file during loading to prevent identical image contamination across splits.
- **Dataset Partitioning (Stratified Split, Seed = 42):**
  - **Training Set (80%):** $\approx 4,488$ images.
  - **Validation Set (10%):** $561$ images.
  - **Test Set (10%):** $561$ images ($231$ Normal Skin, $330$ Psoriasis).
- **Supported File Formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.

---

## 15. Image Preprocessing
Implemented in `train_model.py` and `utils/predictor.py`:
1. **Verification & Format Validation:** `PIL.Image.verify()` ensures file integrity.
2. **Channel Standardization:** Converts all images (grayscale, RGBA, CMYK) to standard 3-channel **RGB**.
3. **Spatial Resizing:** Resized to fixed spatial dimensions of $224 \times 224$ pixels using Bilinear interpolation (`Image.Resampling.BILINEAR`).
4. **Tensor Conversion & Channel Permutation:** Converted from $(H, W, C)$ uint8 NumPy arrays to $(C, H, W)$ float32 PyTorch tensors normalized to $[0.0, 1.0]$.
5. **Z-Score Statistical Normalization:** Scaled using standard ImageNet distribution constants:
   $$\text{Mean} = [0.485, 0.456, 0.406], \quad \text{Std} = [0.229, 0.224, 0.225]$$

---

## 16. Model Training Process
The training routine in `train_model.py` operates as follows:
1. **Feature Extraction:** Pre-extracts dense $1,280$-dimensional embeddings across training, validation, and test sets using the frozen pretrained EfficientNet-B0 backbone.
2. **Imbalance-Weighted Loss Function:** Computes inverse frequency class weights to penalize minority misclassifications:
   $$w_c = \frac{N_{\text{total}}}{2 \times N_c}, \quad \mathcal{L} = \text{CrossEntropyLoss}(\text{weight}=\vec{w})$$
3. **Optimization:** **AdamW** optimizer with learning rate $\eta = 10^{-3}$ and weight decay $\lambda = 10^{-4}$.
4. **Learning Rate Scheduling:** `ReduceLROnPlateau(mode='min', factor=0.5, patience=2)` reduces learning rate when validation loss plateaus.
5. **Early Stopping:** Tracks validation loss with a patience of 5 epochs to prevent overfitting and saves the optimal model weights state.

---

## 17. Model Testing and Evaluation

### Overall Test Metrics

| Metric | Score | Percentage |
| :--- | :--- | :--- |
| **Overall Test Accuracy** | **0.9893** | **98.93%** |
| **Weighted F1-Score** | **0.9893** | **98.93%** |
| **Macro F1-Score** | **0.9890** | **98.90%** |
| **Total Test Images** | **561 images** | **100.0%** |

### Confusion Matrix Breakdown (561 Test Images)

| Actual Class \ Predicted Class | Predicted: NORMAL_SKIN | Predicted: PSORIASIS | Class Recall |
| :--- | :---: | :---: | :---: |
| **Actual: NORMAL_SKIN (231 images)** | **230** (True Negative) | **1** (False Positive) | **99.57%** |
| **Actual: PSORIASIS (330 images)** | **5** (False Negative) | **325** (True Positive) | **98.48%** |
| **Class Precision** | **97.87%** | **99.69%** | — |

---

## 18. API Details

### AI Prediction REST API Endpoint
- **URL:** `POST /predict`
- **Controller:** `routes/predict_routes.py`
- **Content-Type:** `multipart/form-data` (keys: `skin_image`, `file`, or `image`) OR `application/json` (key: `image_path`).
- **Success Response (HTTP 200 OK):**
```json
{
  "status": "success",
  "prediction": "Psoriasis",
  "raw_class": "PSORIASIS",
  "confidence": 98.4,
  "is_confident": true,
  "confidence_warning": null,
  "probabilities": {
    "Normal Skin": 1.6,
    "Psoriasis": 98.4
  },
  "model_architecture": "efficientnet_b0",
  "disclaimer": "This AI result is for educational assistance only and is not a medical diagnosis."
}
```

---

## 19. Database Tables & Entities (10 Relational Tables)
1. **`users`**: Base credentials, email, password hash, role (`patient`, `doctor`, `admin`), phone, active status.
2. **`doctors`**: Doctor profile, specialization, qualifications, experience years, consultation fee, approval flag (`is_approved`).
3. **`patients`**: Patient clinical profile, age, gender, blood group, allergies, chronic notes.
4. **`uploaded_images`**: Metadata of uploaded skin lesion images, filesystem paths, file sizes.
5. **`prediction_history`**: Output of the AI model, disease label, confidence score, probabilities JSON, clinical guidance, risk level.
6. **`appointments`**: Scheduling link between patient and doctor, optional attached `image_id`, date, time, status (`Pending`, `Approved`, `Completed`, `Cancelled`).
7. **`prescriptions`**: Official prescription generated by doctor, diagnosis, JSON structured medicines array (name, dosage, frequency, duration), advice.
8. **`notifications`**: In-app alerts, titles, messages, unread flags.
9. **`medical_history`**: Chronological log of past patient medical conditions, treatments, and statuses (`Active`, `Resolved`, `Ongoing`).
10. **`announcements`**: System-wide announcements published by administrators targeting all users, patients, or doctors.

---

## 20. User (Patient) Workflow
1. **Register & Log In:** Enters name, email, phone, password, age, and gender.
2. **Dashboard:** Views recent uploads, upcoming consultation schedules, and recent alerts.
3. **Upload Skin Image:** Drops image in `upload.html`. Client validates $<5\text{MB}$ and format.
4. **View AI Diagnostic Report:** Receives real-time prediction, confidence score, risk indicator, differential breakdown, and clinical overview.
5. **Book Consultation:** Navigates to "Find Doctor", filters by specialization, selects preferred date/time, and links the uploaded scan.
6. **Consultation & Prescription:** Accesses teleconsultation chat/video room and views/prints doctor-authored digital prescriptions.

---

## 21. Admin Workflow
1. **Admin Authentication:** Logs into the protected administrative portal.
2. **System Health Metrics:** Audits platform stats: total patients, total doctors, pending doctor applications, total scans, and total appointments.
3. **Doctor Verification Gate:** Inspects newly registered doctor profiles (qualifications, hospital affiliations) and approves or rejects their accounts.
4. **Platform Auditing:** Reviews uploaded skin lesion logs, checks active appointments, and removes malicious accounts.
5. **Broadcast Announcements:** Posts platform updates to all users or specific roles.

---

## 22. Teleconsultation Workflow
1. **Request Phase:** Patient selects an approved doctor and books an appointment slot with symptoms and an attached scan report.
2. **Confirmation Phase:** Doctor reviews the appointment and patient profile from their dashboard, then clicks **Approve**.
3. **Notification Phase:** Patient receives an automated in-app confirmation notification.
4. **Consultation Phase:** Both parties can open the Chat Channel or launch the Video Consultation Room.
5. **Prescription & Discharge:** Doctor enters the official diagnosis, adds medicines dynamically, and submits. The appointment is marked `Completed` and the patient gains instant access to the printable prescription.

---

## 23. Project Architecture
The platform follows a 3-Tier Model-View-Controller (MVC) design:
1. **Presentation Tier (View):** HTML5 / CSS3 (Dark & Light Glassmorphism) / Bootstrap 5 / JS ES6+ Jinja2 dynamic templates.
2. **Application Tier (Controller):** Flask 3.0 WSGI engine with 8 modular Blueprint routers, RBAC guards, and upload validators.
3. **Data & Intelligence Tier (Model):** SQLAlchemy ORM (10 tables) + PyTorch singleton (`EfficientNet-B0`).

---

## 24. Current Implementation Status
The project is fully developed, trained, tested, and runnable locally:
- PyTorch AI model trained, validated, and saved (`models/skin_classifier.pth`).
- Database seed script (`database/seed_data.py`) creates initial demo accounts for all roles.
- Web UI and all 8 Blueprint routing modules are fully operational.

---

## 25. Completed Features
- [x] PyTorch model training and evaluation pipeline with dataset verification and deduplication.
- [x] Transfer learning with EfficientNet-B0 achieving 98.93% accuracy on test data.
- [x] Preloaded AI inference singleton module in Flask.
- [x] RESTful API `/predict` supporting multipart uploads and JSON paths.
- [x] Multi-role user authentication (Patient, Doctor, Admin) with PBKDF2 SHA-256 hashing.
- [x] Doctor onboarding with mandatory Admin verification/approval gating.
- [x] Drag-and-drop image upload interface with live preview, 5MB file-size checks, and progress animation.
- [x] Comprehensive diagnostic result dashboard with differential confidence distribution, risk level, symptoms, and clinical advice.
- [x] Safety guardrails: warning notices for confidence $<70\%$ and educational disclaimers.
- [x] Doctor search engine with specialization and doctor-name filtering.
- [x] Appointment scheduling workflow connecting patient scan reports to doctor slots.
- [x] Dynamic multi-line digital prescription authoring system.
- [x] Official medical clinic prescription PDF / Print view.
- [x] Admin console with KPI cards, doctor approvals, scan auditing, and announcement broadcasting.
- [x] In-app notification alerts for appointment state changes.
- [x] Responsive UI with modern dark/light mode toggle.

---

## 26. Pending Features (Future Roadmap)
- [ ] Real-time WebRTC live audio/video streaming server.
- [ ] Persistent WebSockets live chat messaging sync across multi-client sessions.
- [ ] Stripe / Razorpay payment gateway integration.
- [ ] Multi-class expansion to 10+ skin disease categories.
- [ ] Production cloud containerization with Docker, Nginx, and Gunicorn.

---

## 27. Limitations
1. Binary classification focus (Normal Skin vs. Psoriasis).
2. Remote camera resolution sensitivity.
3. Sensitivity to blurry/poorly lit input photos (addressed by $<70\%$ confidence warning).
4. Educational triage tool disclaimer (not an autonomous medical diagnosis).

---

## 28. Future Enhancements
1. Multi-disease expansion (HAM10000 / ISIC datasets).
2. Grad-CAM visual explainability heatmaps.
3. Cross-platform mobile application (React Native / Flutter).
4. Twilio / SendGrid SMS and email alerts.

---

## 29. Expected Outcome
The DermaAI platform bridges AI diagnostic screening and real-world teleconsultation, offering high-accuracy triage (98.93%), reducing specialist delays, and providing an integrated workspace for dermatologists.

---

# PROJECT ROADMAP (14 Phases)

| Phase | Phase Name | Tasks Involved | Technologies & Tools | Expected Output | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **1** | **Requirement Analysis** | Define user personas (Patient, Doctor, Admin), establish clinical workflows, specify safety guardrails and confidence thresholds. | Markdown, System Specs | Requirement specification & system architecture design | **Completed** |
| **2** | **Dataset Collection** | Collect clinical image samples of Psoriasis lesions and Normal Skin dermis. | Medical archives, Image repositories | Structured raw dataset directory | **Completed** |
| **3** | **Dataset Cleaning & Verification** | Detect and remove corrupted images, verify MIME formats, compute MD5 hashes to eliminate duplicates. | Python, Pillow, `hashlib`, ThreadPoolExecutor | Deduplicated dataset with integrity log | **Completed** |
| **4** | **Image Preprocessing** | Standardize images to RGB, apply Bilinear resizing to $224 \times 224$, perform ImageNet mean/std normalization. | Python, Pillow, NumPy, Torchvision | Uniform normalized tensor pipeline | **Completed** |
| **5** | **AI Model Selection** | Benchmark architectures; select EfficientNet-B0 for its compound scaling, low parameter footprint (~5.3M), and high feature extraction capacity. | PyTorch, Torchvision Models | Selected EfficientNet-B0 transfer learning architecture | **Completed** |
| **6** | **Model Training** | Extract dense feature embeddings, train custom classifier head with Dropout (0.3), optimize with AdamW, apply class-weighted CrossEntropy loss and early stopping. | PyTorch, CUDA / CPU, AdamW, ReduceLROnPlateau | Trained model checkpoint (`skin_classifier.pth`) | **Completed** |
| **7** | **Model Evaluation** | Test trained model on untouched $10\%$ test set ($561$ images); compute Accuracy, Weighted F1, Macro F1, Precision, Recall, and Confusion Matrix. | Scikit-Learn, NumPy, JSON | Evaluation report ($98.93\%$ Accuracy) & `class_mapping.json` | **Completed** |
| **8** | **Backend Development** | Build Flask application factory, configure modular Blueprints, implement password hashing and RBAC decorators. | Python, Flask, Werkzeug | Robust backend routing and controller logic | **Completed** |
| **9** | **Frontend Development** | Create responsive HTML5 templates, design custom glassmorphic CSS theme with dark/light mode toggle, build drag-and-drop upload and dynamic prescription tables. | HTML5, CSS3, JavaScript ES6+, Bootstrap 5 | Complete multi-portal web UI | **Completed** |
| **10** | **AI Model Integration** | Build thread-safe `SkinDiseasePredictor` singleton in Flask, load model checkpoint into memory once on startup, create `/predict` REST endpoint. | PyTorch, Flask, Pillow | Real-time in-app AI inference engine | **Completed** |
| **11** | **Database Integration** | Design 10 relational tables in SQLAlchemy and MySQL DDL schema, create seed script for demo data. | SQLite, Flask-SQLAlchemy, PyMySQL, SQL | Fully seeded relational database with foreign key cascades | **Completed** |
| **12** | **Testing & Validation** | End-to-end verification of authentication, upload pipeline, AI inference, appointment booking, doctor approvals, and prescription printing. | Python unittest, Manual UI testing | Verified bug-free platform functionality | **Completed** |
| **13** | **Deployment** | Production containerization (Docker), WSGI server configuration (Gunicorn), reverse proxy setup (Nginx), and cloud hosting (AWS/GCP). | Docker, Gunicorn, Nginx, Linux | Publicly accessible cloud web deployment | **In Progress** |
| **14** | **Documentation & Final Presentation** | Prepare academic project report, create architecture diagrams, compile code documentation, and prepare presentation slide deck for HOD review. | Markdown, LaTeX, Mermaid | Final comprehensive HOD review package | **Completed** |

---

# WHAT I SHOULD SHOW MY HOD (Top 10 Points)

1. **Working AI Model & High Accuracy:** Fine-tuned **EfficientNet-B0** transfer learning model running in PyTorch with **98.93% accuracy** and **98.93% weighted F1-score** on test data.
2. **Live Image Upload & Diagnostic Report:** Real-time file upload, live preview, probability bars, risk indicators, and clinical advice.
3. **Clinical Safety Guardrails:** Automatic warning notice for confidence $<70\%$ and educational medical disclaimer.
4. **Three-Tier Role-Based Access Control (RBAC):** Separate portals for Patients, Doctors, and Administrators protected by session decorators and password hashing.
5. **Doctor Onboarding & Admin Approval Gate:** Verification gate where doctor registrations must be approved by the Admin before accessing clinical tools.
6. **Doctor Search & Filter Engine:** Finding specialists by medical specialization or name and booking appointments with attached scans.
7. **Doctor Dashboard & Appointment Management:** Reviewing patient history, accepting consultation requests, and managing schedules.
8. **Dynamic Digital Prescription Generator:** Interactive builder for medication rows (dosage, frequency, duration).
9. **Printable Medical Prescription PDF:** Formatted clinical prescription with clinic branding, patient demographics, and digital signature line.
10. **Clean Modular Architecture:** 8 modular Flask Blueprints, 10 relational tables, and preloaded PyTorch singleton for zero inference latency overhead.
