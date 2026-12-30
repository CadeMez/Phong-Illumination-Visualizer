# Phong Illumination Visualizer

An interactive 3D visualizer for the **Phong Illumination model**, built from scratch in raw **WebGPU** and **WGSL** with zero external libraries.

## How to Run
Open `index.html` in Google Chrome (or any WebGPU-supported browser).

## Lighting Model
Surface shading is computed per pixel in the WGSL fragment shader using interpolated world-space normals:

$$I = k_a \cdot I_a + k_d \cdot (N \cdot L) + k_s \cdot (R \cdot V)^n$$

* **Ambient:** Constant base illumination applied across the surface.
* **Diffuse:** Depends on the angle between the surface normal ($N$) and light direction ($L$).
* **Specular:** Depends on the angle between the reflected light ($R$) and view direction ($V$), controlled by the shininess exponent ($n$).

## Interactive Controls

| Control | Description |
| :--- | :--- |
| **Mouse drag / wheel / double-click** | Trackball orbit camera (no gimbal lock), zoom in/out, and reset view |
| **Ambient / Diffuse / Specular / Phong View** | Isolates an individual lighting term or displays the combined result; updates status and equation text |
| **Single Sphere / Three-Sphere Cluster** | Switches between one sphere and three overlapping spheres to show lighting across different surface normals |
| **Light X, Y, Z** | Moves the light position ($L$) |
| **Ambient $k_a$, Diffuse $k_d$, Specular $k_s$** | Adjusts the strength of each lighting term |
| **Shininess (1–256)** | Controls highlight sharpness ($n$) |
| **Light color / Object color** | Changes the light intensity color and material color |