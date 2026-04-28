# Project Showcase Website

This is a modern, responsive showcase website for the **Federated Deep Learning Based Intrusion Detection System**.

## Features
- **Hero Section**: High-impact title and animated gradients.
- **Problem & Solution**: Comparative analysis of centralized vs federated systems.
- **Interactive Simulation**: Animated FL training process (Clients ➔ Server).
- **Results Dashboard**: Real performance metrics with animated counters.
- **Dynamic Chart**: Performance graph showing accuracy over 20 communication rounds.
- **Key Insights**: Deep dive into the results and trade-offs.

## Tech Stack
- **Structure**: HTML5
- **Styling**: Tailwind CSS (Modern UI, Glassmorphism)
- **Charts**: Chart.js
- **Icons**: Lucide Icons (SVG)
- **Animations**: Custom JS Intersection Observer + CSS Keyframes

## How to Run
Since this is a static website, you can run it without any complex setup:

1. **Option 1: Direct Open**
   Open `index.html` in any modern web browser.

2. **Option 2: Using Python (Recommended)**
   If you want to serve it locally:
   ```bash
   cd showcase-website
   python3 -m http.server 8000
   ```
   Then visit `http://localhost:8000`.

## Directory Structure
- `index.html`: Main structure and Tailwind configuration.
- `css/styles.css`: Custom animations and glassmorphism.
- `js/scripts.js`: Chart initialization and simulation logic.
- `assets/`: Directory for any future images or videos.
