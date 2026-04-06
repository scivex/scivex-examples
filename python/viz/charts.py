"""Various chart types with pyscivex."""
import pyscivex as sv
import math

# Line plot
fig1 = sv.Figure()
xs = [float(i) * 0.1 for i in range(100)]
ys = [math.sin(x) for x in xs]
fig1.line_plot(xs, ys)
fig1.title("Sine Wave")
fig1.x_label("x")
fig1.y_label("sin(x)")
svg = fig1.to_svg()
print(f"Line plot SVG: {len(svg)} chars")

# Scatter plot
fig2 = sv.Figure()
sx = [float(i) for i in range(50)]
sy = [2.0 * x + 5.0 + (x % 7) for x in sx]
fig2.scatter_plot(sx, sy)
fig2.title("Scatter Data")
svg2 = fig2.to_svg()
print(f"Scatter plot SVG: {len(svg2)} chars")

# Bar plot
fig3 = sv.Figure()
categories = ["A", "B", "C", "D", "E"]
values = [23.0, 45.0, 12.0, 67.0, 34.0]
fig3.bar_plot(categories, values)
fig3.title("Sales by Category")
svg3 = fig3.to_svg()
print(f"Bar plot SVG: {len(svg3)} chars")

# Histogram
fig4 = sv.Figure()
data = [math.sin(i * 0.1) * 10 + 50 for i in range(200)]
fig4.histogram(data, 20)
fig4.title("Distribution")
svg4 = fig4.to_svg()
print(f"Histogram SVG: {len(svg4)} chars")

# Heatmap
fig5 = sv.Figure()
matrix = [[float(i + j) for j in range(5)] for i in range(5)]
fig5.heatmap(matrix)
fig5.title("Heatmap")
svg5 = fig5.to_svg()
print(f"Heatmap SVG: {len(svg5)} chars")

# Save one to file
fig1.save_svg("/tmp/scivex_sine.svg")
print("\nSaved sine wave to /tmp/scivex_sine.svg")
