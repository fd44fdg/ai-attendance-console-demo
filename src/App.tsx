/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState } from 'react';
import * as faceapi from '@vladmandic/face-api';
import {
  Activity,
  AlertCircle,
  Camera,
  Loader2,
  ScanFace,
  ShieldCheck,
  UserRoundSearch,
} from 'lucide-react';

const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
const HISTORY_LIMIT = 28;
const HISTORY_INTERVAL_MS = 450;
const DETECTION_INTERVAL_MS = 220;
const EMOTION_KEYS = ['happy', 'neutral', 'surprised', 'sad'] as const;

type Status = 'loading_models' | 'starting_camera' | 'scanning' | 'error';
type EmotionKey = (typeof EMOTION_KEYS)[number];
type EmotionSeries = Record<EmotionKey, number>;
type EmotionSnapshot = Record<EmotionKey, number> & { time: string };
type ExpressionLike = Partial<Record<EmotionKey | 'angry' | 'fearful' | 'disgusted', number>>;
type Metrics = {
  dominantEmotion: string;
  confidence: number;
  faceCount: number;
  liveness: number;
  lastSeen: string;
};

const initialMetrics: Metrics = {
  dominantEmotion: '待识别',
  confidence: 0,
  faceCount: 0,
  liveness: 0,
  lastSeen: '--:--:--',
};

const chartColors: Record<EmotionKey, string> = {
  happy: '#ff8a3d',
  neutral: '#6ee7f9',
  surprised: '#fde047',
  sad: '#7c83ff',
};

const emotionLabels: Record<EmotionKey, string> = {
  happy: '愉悦',
  neutral: '平静',
  surprised: '警觉',
  sad: '疲惫',
};

const emptyEmotionProfile: EmotionSeries = {
  happy: 0,
  neutral: 0,
  surprised: 0,
  sad: 0,
};

function clamp(value: number, min = 0, max = 1) {
  return Math.min(max, Math.max(min, value));
}

function formatTime(date = new Date()) {
  return date.toLocaleTimeString('zh-CN', { hour12: false });
}

function getDominantEmotion(expressions?: ExpressionLike) {
  if (!expressions) {
    return { label: '待识别', confidence: 0 };
  }

  const [label, confidence] = Object.entries(expressions).reduce(
    (best, current) => (current[1] > best[1] ? current : best),
    ['neutral', 0] as [string, number],
  );

  const emotionMap: Record<string, string> = {
    happy: '愉悦',
    neutral: '平静',
    surprised: '惊讶',
    sad: '疲惫',
    angry: '紧张',
    fearful: '警觉',
    disgusted: '抗拒',
  };

  return { label: emotionMap[label] ?? label, confidence };
}

function normalizeExpressions(expressions?: ExpressionLike) {
  const normalized: Record<EmotionKey, number> = {
    happy: clamp(expressions?.happy ?? 0),
    neutral: clamp(expressions?.neutral ?? 0),
    surprised: clamp(expressions?.surprised ?? 0),
    sad: clamp(expressions?.sad ?? 0),
  };

  const total = normalized.happy + normalized.neutral + normalized.surprised + normalized.sad;
  if (total <= 0.001) {
    normalized.neutral = 1;
    return normalized;
  }

  (Object.keys(normalized) as EmotionKey[]).forEach((key) => {
    normalized[key] = normalized[key] / total;
  });

  return normalized;
}

function buildDisplayEmotionProfile(expressions?: ExpressionLike): EmotionSeries {
  const positive = clamp(expressions?.happy ?? 0);
  const neutral = clamp(expressions?.neutral ?? 0);
  const alert = clamp(
    (expressions?.surprised ?? 0) +
      ((expressions?.angry ?? 0) * 0.45) +
      ((expressions?.fearful ?? 0) * 0.35),
  );
  const fatigue = clamp(
    (expressions?.sad ?? 0) +
      ((expressions?.fearful ?? 0) * 0.2) +
      ((expressions?.disgusted ?? 0) * 0.45),
  );

  const merged: EmotionSeries = {
    happy: positive,
    neutral: neutral * 0.88,
    surprised: alert,
    sad: fatigue,
  };

  const total = Object.values(merged).reduce((sum, value) => sum + value, 0);
  if (total <= 0.001) {
    return { ...emptyEmotionProfile, neutral: 1 };
  }

  const normalized = { ...merged } as EmotionSeries;
  (Object.keys(normalized) as EmotionKey[]).forEach((key) => {
    normalized[key] = Math.pow(normalized[key] / total, 0.82);
  });

  const adjustedTotal = Object.values(normalized).reduce((sum, value) => sum + value, 0) || 1;
  (Object.keys(normalized) as EmotionKey[]).forEach((key) => {
    normalized[key] = normalized[key] / adjustedTotal;
  });

  return normalized;
}

function toChartPoint(history: EmotionSnapshot[], key: EmotionKey) {
  if (history.length === 0) {
    return '';
  }

  const width = 100;
  const height = 100;
  return history
    .map((item, index) => {
      const x = history.length === 1 ? width / 2 : (index / (history.length - 1)) * width;
      const y = height - item[key] * height;
      return `${x},${y}`;
    })
    .join(' ');
}

function drawFeature(ctx: CanvasRenderingContext2D, points: faceapi.Point[], closePath = false) {
  if (points.length === 0) {
    return;
  }

  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  points.slice(1).forEach((point) => ctx.lineTo(point.x, point.y));
  if (closePath) {
    ctx.closePath();
  }
  ctx.stroke();
}

function getLandmarkPoints(landmarks: any, candidates: string[]) {
  for (const name of candidates) {
    const method = landmarks?.[name];
    if (typeof method === 'function') {
      const points = method.call(landmarks);
      if (Array.isArray(points) && points.length > 0) {
        return points as faceapi.Point[];
      }
    }
  }
  return [] as faceapi.Point[];
}

function drawFaceOverlay(canvas: HTMLCanvasElement, detections: any[]) {
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return;
  }

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(110, 231, 249, 0.9)';
  ctx.shadowColor = 'rgba(110, 231, 249, 0.35)';
  ctx.shadowBlur = 12;

  detections.forEach((detection, index) => {
    const box = detection.detection.box;
    const { label, confidence } = getDominantEmotion(detection.expressions);
    const landmarks = detection.landmarks;

    ctx.strokeStyle = 'rgba(110, 231, 249, 0.9)';
    ctx.setLineDash([10, 6]);
    ctx.strokeRect(box.x, box.y, box.width, box.height);
    ctx.setLineDash([]);

    ctx.fillStyle = 'rgba(4, 17, 28, 0.82)';
    ctx.fillRect(box.x, Math.max(12, box.y - 34), 168, 26);
    ctx.fillStyle = '#d8fbff';
    ctx.font = '12px "IBM Plex Mono", monospace';
    ctx.fillText(`FACE-${index + 1} / ${label} ${(confidence * 100).toFixed(0)}%`, box.x + 10, Math.max(30, box.y - 16));

    ctx.strokeStyle = 'rgba(255, 138, 61, 0.95)';
    drawFeature(ctx, getLandmarkPoints(landmarks, ['getJawOutline']));

    ctx.strokeStyle = 'rgba(110, 231, 249, 0.95)';
    drawFeature(ctx, getLandmarkPoints(landmarks, ['getLeftEye']), true);
    drawFeature(ctx, getLandmarkPoints(landmarks, ['getRightEye']), true);
    drawFeature(ctx, getLandmarkPoints(landmarks, ['getLeftEyeBrow', 'getLeftEyebrow']));
    drawFeature(ctx, getLandmarkPoints(landmarks, ['getRightEyeBrow', 'getRightEyebrow']));

    ctx.strokeStyle = 'rgba(253, 224, 71, 0.95)';
    drawFeature(ctx, getLandmarkPoints(landmarks, ['getNose']));

    ctx.strokeStyle = 'rgba(124, 131, 255, 0.95)';
    drawFeature(ctx, getLandmarkPoints(landmarks, ['getMouth']), true);

    ctx.fillStyle = 'rgba(216, 251, 255, 0.9)';
    landmarks.positions.forEach((point: faceapi.Point, pointIndex: number) => {
      if (pointIndex % 3 !== 0) {
        return;
      }
      ctx.beginPath();
      ctx.arc(point.x, point.y, 1.75, 0, Math.PI * 2);
      ctx.fill();
    });
  });

  ctx.shadowBlur = 0;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const requestRef = useRef<number>();
  const lastHistoryUpdateRef = useRef(0);
  const isDetectingRef = useRef(false);
  const detectionInFlightRef = useRef(false);
  const lastPositiveDetectionRef = useRef(0);
  const [status, setStatus] = useState<Status>('loading_models');
  const [errorMessage, setErrorMessage] = useState('');
  const [metrics, setMetrics] = useState<Metrics>(initialMetrics);
  const [history, setHistory] = useState<EmotionSnapshot[]>([]);
  const [emotionProfile, setEmotionProfile] = useState<EmotionSeries>(emptyEmotionProfile);
  const [clock, setClock] = useState(() => formatTime());
  const [detectorHint, setDetectorHint] = useState('等待视频流初始化');

  useEffect(() => {
    const timer = window.setInterval(() => setClock(formatTime()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const loadModels = async () => {
      try {
        setStatus('loading_models');
        await Promise.all([
          faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
          faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
          faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL),
        ]);
        startCamera();
      } catch (err) {
        console.error('Error loading models:', err);
        setStatus('error');
        setErrorMessage('AI 模型加载失败，请检查网络连接。');
      }
    };

    loadModels();

    return () => {
      if (requestRef.current) {
        window.clearTimeout(requestRef.current);
      }
      if (videoRef.current?.srcObject) {
        const stream = videoRef.current.srcObject as MediaStream;
        stream.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const scheduleNextDetection = (delay = DETECTION_INTERVAL_MS) => {
    if (requestRef.current) {
      window.clearTimeout(requestRef.current);
    }
    requestRef.current = window.setTimeout(detectFaces, delay);
  };

  const ensureCanvasSize = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.videoWidth === 0 || video.videoHeight === 0) {
      return false;
    }

    const width = video.videoWidth;
    const height = video.videoHeight;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    faceapi.matchDimensions(canvas, { width, height });
    return true;
  };

  const beginDetectionLoop = () => {
    if (isDetectingRef.current) {
      return;
    }

    if (!ensureCanvasSize()) {
      scheduleNextDetection(120);
      return;
    }

    setStatus('scanning');
    setDetectorHint('正在扫描人脸特征点');
    isDetectingRef.current = true;
    scheduleNextDetection(30);
  };

  const startCamera = async () => {
    setStatus('starting_camera');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          void videoRef.current?.play().catch(() => undefined);
          beginDetectionLoop();
        };
      }
    } catch (err) {
      console.error('Error accessing camera:', err);
      setStatus('error');
      const message =
        err instanceof DOMException && err.name === 'NotReadableError'
          ? '摄像头当前被其他应用或浏览器标签页占用，请先关闭占用后重试。'
          : '无法访问摄像头，请确保已授予摄像头权限。';
      setErrorMessage(message);
    }
  };

  const handleVideoReady = () => {
    beginDetectionLoop();
  };

  const detectFaces = async () => {
    if (!videoRef.current || !canvasRef.current) {
      isDetectingRef.current = false;
      return;
    }

    if (detectionInFlightRef.current) {
      scheduleNextDetection();
      return;
    }

    try {
      detectionInFlightRef.current = true;
      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video.ended) {
        isDetectingRef.current = false;
        return;
      }

      if (video.paused) {
        void video.play().catch(() => undefined);
        setDetectorHint('视频流已连接，正在等待浏览器恢复播放');
        scheduleNextDetection(160);
        return;
      }

      if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0 || !ensureCanvasSize()) {
        setDetectorHint('视频流已连接，正在等待画面帧稳定');
        scheduleNextDetection(120);
        return;
      }

      const displaySize = { width: canvas.width, height: canvas.height };

      const detections = await faceapi
        .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.35 }))
        .withFaceLandmarks()
        .withFaceExpressions();

      const resizedDetections = faceapi.resizeResults(detections, displaySize);
      drawFaceOverlay(canvas, resizedDetections);

      const primaryFace = detections[0];
      if (primaryFace) {
        const rawExpressionValues = normalizeExpressions(primaryFace.expressions as unknown as ExpressionLike);
        const expressionValues = buildDisplayEmotionProfile(primaryFace.expressions as unknown as ExpressionLike);
        const dominant = getDominantEmotion(expressionValues);
        const detectionScore = clamp(primaryFace.detection.score ?? 0);
        const liveness = clamp(
          (detectionScore * 0.45) +
            (rawExpressionValues.happy * 0.2) +
            (rawExpressionValues.surprised * 0.15) +
            (rawExpressionValues.neutral * 0.2),
        );
        setEmotionProfile(expressionValues);

        setMetrics({
          dominantEmotion: dominant.label,
          confidence: detectionScore,
          faceCount: detections.length,
          liveness,
          lastSeen: formatTime(),
        });
        setDetectorHint(`已识别 ${detections.length} 张人脸 / ${dominant.label} / ${(detectionScore * 100).toFixed(0)}%`);
        lastPositiveDetectionRef.current = Date.now();

        const now = Date.now();
        if (now - lastHistoryUpdateRef.current >= HISTORY_INTERVAL_MS) {
          lastHistoryUpdateRef.current = now;
          const snapshot: EmotionSnapshot = {
            happy: expressionValues.happy,
            neutral: expressionValues.neutral,
            surprised: expressionValues.surprised,
            sad: expressionValues.sad,
            time: formatTime(),
          };
          setHistory((current) => [...current.slice(-(HISTORY_LIMIT - 1)), snapshot]);
        }
      } else {
        const recentlyDetected = Date.now() - lastPositiveDetectionRef.current < 1200;
        if (!recentlyDetected) {
          setMetrics((current) => ({
            ...current,
            dominantEmotion: '未检测到人脸',
            confidence: 0,
            faceCount: 0,
            liveness: 0,
          }));
          setEmotionProfile(emptyEmotionProfile);
          setDetectorHint('未检测到人脸，请正对镜头并提高环境光照');
        }
      }
    } catch (err) {
      console.error('Detection error:', err);
      setDetectorHint('检测处理中断，正在自动重试');
    } finally {
      detectionInFlightRef.current = false;
    }

    scheduleNextDetection();
  };

  return (
    <div className="app-shell">
      <div className="app-grid">
        <section className="hero-panel">
          <div className="hero-copy">
            <div className="eyebrow">
              <ScanFace size={18} />
              <span>AI Attendance Console</span>
            </div>
            <h1>基于视觉识别的自动化考勤系统</h1>
            <p>
              面向 Python / OpenCV / Flask / MySQL / Docker 架构的前端识别终端原型，补齐面部轮廓绘制、
              情绪曲线展示与考勤态势面板。
            </p>
          </div>

          <div className="scanner-shell">
            <div className="scanner-stage">
              {status === 'error' ? (
                <div className="error-state">
                  <AlertCircle size={48} />
                  <p>{errorMessage}</p>
                </div>
              ) : (
                <>
                  <video
                    ref={videoRef}
                    autoPlay
                    muted
                    playsInline
                    onLoadedData={handleVideoReady}
                    onCanPlay={handleVideoReady}
                    className="scanner-video"
                  />
                  <canvas ref={canvasRef} className="scanner-canvas" />
                </>
              )}

              {status !== 'error' && (
                <div className="scanner-overlay">
                  <div className="corner-bracket corner-tl" />
                  <div className="corner-bracket corner-tr" />
                  <div className="corner-bracket corner-bl" />
                  <div className="corner-bracket corner-br" />
                  {status === 'scanning' && <div className="scanner-line" />}

                  <div className="scanner-hud top">
                    <span>SYNC / {clock}</span>
                    <span>MODE / LIVE DETECT</span>
                    <span>PIPELINE / FACE + EMOTION</span>
                  </div>

                  <div className="scanner-hud bottom">
                    {status === 'loading_models' && (
                      <div className="status-chip">
                        <Loader2 className="spin" size={16} />
                        正在加载检测模型
                      </div>
                    )}
                    {status === 'starting_camera' && (
                      <div className="status-chip">
                        <Camera size={16} />
                        正在连接摄像头
                      </div>
                    )}
                    {status === 'scanning' && (
                      <div className="status-chip live">
                        <span className="live-dot" />
                        实时识别运行中
                      </div>
                    )}
                    <div className="status-meta">
                      <span>考勤终端 A-07</span>
                      <span>检测人数 {metrics.faceCount}</span>
                      <span>{detectorHint}</span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </section>

        <aside className="side-panel">
          <div className="panel-card metrics-card">
            <div className="panel-head">
              <h2>识别态势</h2>
              <ShieldCheck size={18} />
            </div>
            <div className="metric-row">
              <span>当前情绪</span>
              <strong>{metrics.dominantEmotion}</strong>
            </div>
            <div className="metric-row">
              <span>检测置信度</span>
              <strong>{(metrics.confidence * 100).toFixed(1)}%</strong>
            </div>
            <div className="metric-row">
              <span>活体评分</span>
              <strong>{(metrics.liveness * 100).toFixed(0)} / 100</strong>
            </div>
            <div className="metric-row">
              <span>最近识别</span>
              <strong>{metrics.lastSeen}</strong>
            </div>

            <div className="meter-group">
              <label>活体校验强度</label>
              <div className="meter-track">
                <div className="meter-fill warm" style={{ width: `${metrics.liveness * 100}%` }} />
              </div>
            </div>

            <div className="meter-group">
              <label>识别稳定度</label>
              <div className="meter-track">
                <div className="meter-fill cool" style={{ width: `${metrics.confidence * 100}%` }} />
              </div>
            </div>
          </div>

          <div className="panel-card">
            <div className="panel-head">
              <h2>情绪曲线</h2>
              <Activity size={18} />
            </div>

            <div className="emotion-chart">
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="chart-svg">
                {[25, 50, 75].map((line) => (
                  <line key={line} x1="0" y1={line} x2="100" y2={line} className="chart-grid" />
                ))}
                {EMOTION_KEYS.map((key) => (
                  <polyline
                    key={key}
                    fill="none"
                    stroke={chartColors[key]}
                    strokeWidth="2.2"
                    points={toChartPoint(history, key)}
                  />
                ))}
              </svg>
            </div>

            <div className="legend">
              {EMOTION_KEYS.map((key) => (
                <div key={key} className="legend-item">
                  <span className="legend-dot" style={{ backgroundColor: chartColors[key] }} />
                  <span>{emotionLabels[key]}</span>
                  <strong>{(emotionProfile[key] * 100).toFixed(0)}%</strong>
                </div>
              ))}
            </div>
          </div>

          <div className="panel-card">
            <div className="panel-head">
              <h2>考勤业务映射</h2>
              <UserRoundSearch size={18} />
            </div>
            <div className="scenario-list">
              <div>
                <strong>面部轮廓 UI</strong>
                <p>自定义绘制下颌线、眼眉、鼻梁、嘴部闭合轮廓，替代默认 demo 叠层。</p>
              </div>
              <div>
                <strong>情绪曲线 UI</strong>
                <p>对 happy / neutral / surprised / sad 做时间序列采样，便于考勤过程异常分析。</p>
              </div>
              <div>
                <strong>考勤接口衔接</strong>
                <p>当前前端已具备识别态势卡片，可直接对接 Flask REST API 的签到/签退结果。</p>
              </div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
