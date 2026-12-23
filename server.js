const express = require("express");
const cors = require("cors");
const multer = require("multer");
const { S3Client, PutObjectCommand, GetObjectCommand } = require("@aws-sdk/client-s3");
const { GlueClient, StartJobRunCommand, GetJobRunCommand } = require("@aws-sdk/client-glue");

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static("."));

const REGION = "eu-north-1";
const BUCKET = "cloud-dist-project-2026-yousef";
const JOB_NAME = "F15-spark";

const s3 = new S3Client({ region: REGION });
const glue = new GlueClient({ region: REGION });
const upload = multer({ storage: multer.memoryStorage() });

app.post("/api/upload", upload.single("file"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "لم يتم إرسال ملف." });

    const s3Key = `uploads/${Date.now()}_${req.file.originalname}`;
    await s3.send(new PutObjectCommand({
      Bucket: BUCKET,
      Key: s3Key,
      Body: req.file.buffer,
      ContentType: req.file.mimetype
    }));

    res.json({
      message: "تم رفع الملف إلى S3 بنجاح",
      s3Path: `s3://${BUCKET}/${s3Key}`,
      key: s3Key
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post("/api/run-job", async (req, res) => {
  try {
    const executors = Number(req.body.executors) || 1;
    const numberOfWorkers = executors + 1;
    const s3Path = req.body.s3Path;

    if (!s3Path) {
      return res.status(400).json({ error: "يجب رفع ملف أولاً قبل تشغيل المهمة." });
    }

    const command = new StartJobRunCommand({
      JobName: JOB_NAME,
      WorkerType: "G.1X",
      NumberOfWorkers: numberOfWorkers,
      Arguments: {
        "--input_path": s3Path
      }
    });

    const data = await glue.send(command);
    res.json({ jobRunId: data.JobRunId, numberOfWorkers, executors });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get("/api/job-status/:jobRunId", async (req, res) => {
  try {
    const data = await glue.send(new GetJobRunCommand({
      JobName: JOB_NAME,
      RunId: req.params.jobRunId
    }));
    const run = data.JobRun;
    res.json({
      status: run.JobRunState,
      startedOn: run.StartedOn,
      completedOn: run.CompletedOn,
      executionTimeSec: run.ExecutionTime,
      errorMessage: run.ErrorMessage || null
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get("/api/result/:executors", async (req, res) => {
  try {
    const key = `results/run_${req.params.executors}_executors.json`;
    const data = await s3.send(new GetObjectCommand({ Bucket: BUCKET, Key: key }));
    const bodyText = await data.Body.transformToString();
    res.json(JSON.parse(bodyText));
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.listen(3000, () => {
  console.log("Server running on http://localhost:3000");
});