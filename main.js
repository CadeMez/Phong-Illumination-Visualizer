// Phong Illumination Visualizer (WebGPU)
// Renders a sphere lit with the Phong model (ambient + diffuse + specular).

let device, context, pipeline, vertexBuffer, indexBuffer, indexCount, depthTexture;
const canvas = document.getElementById("gpu-canvas");

// Vector helpers
const vcross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vdot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vnorm = a => { const l = Math.hypot(...a); return a.map(v => v / l); };

function perspective(fov, aspect, near, far) {
    const f = 1.0 / Math.tan(fov / 2); // fov is in radians
    return [
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, far / (near - far), -1,
        0, 0, (near * far) / (near - far), 0
    ];
}

function lookAt(eye, target, up) {
    const z = vnorm(eye.map((v, i) => v - target[i]));
    const x = vnorm(vcross(up, z));
    const y = vcross(z, x);

    // Keep the matrix in column-major order for WGSL.
    return [
        x[0], y[0], z[0], 0,
        x[1], y[1], z[1], 0,
        x[2], y[2], z[2], 0,
        -vdot(x, eye), -vdot(y, eye), -vdot(z, eye), 1
    ];
}

function multiplyMatrices(a, b) {
    const result = new Array(16).fill(0);
    // i is the output column and j is the row in column-major storage.
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            for (let k = 0; k < 4; k++) {
                result[i * 4 + j] += a[k * 4 + j] * b[i * 4 + k];
            }
        }
    }
    return result;
}

function createSphere(latBands, lonBands) {
    const vertices = [];
    const indices = [];

    for (let latNumber = 0; latNumber <= latBands; latNumber++) {
        const theta = latNumber * Math.PI / latBands;
        // Include both ends so the longitude seam closes.
        for (let lonNumber = 0; lonNumber <= lonBands; lonNumber++) {
            const phi = lonNumber * 2 * Math.PI / lonBands;
            const x = Math.sin(theta) * Math.cos(phi);
            const y = Math.cos(theta);
            const z = Math.sin(theta) * Math.sin(phi);
            vertices.push(x, y, z);
        }
    }

    // Split each grid cell into two triangles.
    for (let latNumber = 0; latNumber < latBands; latNumber++) {
        for (let lonNumber = 0; lonNumber < lonBands; lonNumber++) {
            const i1 = latNumber * (lonBands + 1) + lonNumber;
            const i2 = i1 + 1;
            const i3 = (latNumber + 1) * (lonBands + 1) + lonNumber;
            const i4 = i3 + 1;
            indices.push(i1, i2, i3);
            indices.push(i2, i4, i3);
        }
    }

    return { vertices, indices };
}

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