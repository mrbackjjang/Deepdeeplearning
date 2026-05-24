const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

const predictionText = document.getElementById("prediction");
const statusText = document.getElementById("status-text");

const HAND_CONNECTIONS = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [5,9],[9,10],[10,11],[11,12],
    [9,13],[13,14],[14,15],[15,16],
    [13,17],[17,18],[18,19],[19,20],
    [0,17]
];

let latestHands = [];
let lastPredictTime = 0;

function resizeCanvas() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
}

window.addEventListener("resize", resizeCanvas);
resizeCanvas();

function toCanvasPoint(lm) {
    return {
        x: lm.x * canvas.width,
        y: lm.y * canvas.height
    };
}

function drawGlowLine(p1, p2) {
    ctx.save();

    ctx.shadowColor = "rgba(0, 255, 255, 0.9)";
    ctx.shadowBlur = 20;
    ctx.strokeStyle = "rgba(0, 255, 255, 0.6)";
    ctx.lineWidth = 9;
    ctx.lineCap = "round";

    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();

    ctx.shadowBlur = 0;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = 2.6;

    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();

    ctx.restore();
}

function drawDot(p) {
    ctx.save();

    ctx.shadowColor = "rgba(0, 255, 255, 1)";
    ctx.shadowBlur = 20;
    ctx.fillStyle = "rgba(0, 255, 255, 0.95)";

    ctx.beginPath();
    ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.fillStyle = "white";

    ctx.beginPath();
    ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
}

function drawHands(hands) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    hands.forEach(hand => {
        const points = hand.map(toCanvasPoint);

        HAND_CONNECTIONS.forEach(([a, b]) => {
            drawGlowLine(points[a], points[b]);
        });

        points.forEach(p => {
            drawDot(p);
        });
    });
}

async function sendToPythonModel(hands) {
    const now = Date.now();

    // 너무 자주 보내지 않기: 약 5fps로 prediction 요청
    if (now - lastPredictTime < 200) return; // 1초 / 0.2초(200ms) => 5fps
    lastPredictTime = now;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                hands: hands
            })
        });

        const data = await response.json();
        predictionText.textContent = data.prediction;
    } catch (error) {
        console.error(error);
    }
}

const hands = new Hands({
    locateFile: file => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
    }
});

hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 0,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
});

hands.onResults(results => {

    // 모든 손 landmark
    latestHands = results.multiHandLandmarks || [];

    // 오른손만 저장할 배열
    const rightHands = [];

    // MediaPipe handedness 정보
    const handedness = results.multiHandedness || [];

    latestHands.forEach((hand, index) => {

        const label = handedness[index]?.label;

        // 오른손만 Python 모델에 보냄
        if (label === "Left") {
            rightHands.push(hand);
        }
    });

    // 상태 텍스트
    if (latestHands.length > 0) {
        statusText.textContent = "Hand Tracking";
    } else {
        statusText.textContent = "Camera Active";
        predictionText.textContent = "Waiting for hand...";
    }

    // 화면에는 양손 다 그림
    drawHands(latestHands);

    // 예측에는 오른손만 사용
    sendToPythonModel(rightHands);
});
/*
hands.onResults(results => {
    latestHands = results.multiHandLandmarks || [];

    if (latestHands.length > 0) {
        statusText.textContent = "Hand Tracking";
    } else {
        statusText.textContent = "Camera Active";
        predictionText.textContent = "Waiting for hand...";
    }

    drawHands(latestHands);
    sendToPythonModel(latestHands);
});*/

const camera = new Camera(video, {
    onFrame: async () => {
        await hands.send({ image: video });
    },
    width: 1280,
    height: 720
});

camera.start();