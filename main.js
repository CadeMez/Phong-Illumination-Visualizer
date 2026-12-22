// Phong Illumination Visualizer (WebGPU)
// Renders a sphere lit with the Phong model (ambient + diffuse + specular).

let device, context, pipeline, vertexBuffer, indexBuffer, indexCount, depthTexture;
const canvas = document.getElementById("gpu-canvas");

function setCanvasSize(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }
}

async function init() {
    if (!navigator.gpu) {
        console.error("WebGPU is not supported in this browser.");
        return;
    }

    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
        console.error("Failed to get GPU adapter.");
        return;
    }

    device = await adapter.requestDevice();
    context = canvas.getContext("webgpu");
    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    setCanvasSize(canvas);

    context.configure({
        device: device,
        format: canvasFormat,
        alphaMode: "premultiplied",
    });
}

init();