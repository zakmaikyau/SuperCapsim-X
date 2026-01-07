# SuperCapsim-X: Step-by-Step User Guide

This guide walks you through a typical research session using **SuperCapsim-X** to screen a new carbon material.

## 1. Setting Your Material Profile
On the left-hand sidebar, you can define the physical characteristics of your "digital" electrode:

* **Surface Area ($SSA$):** Increase this to simulate high-porosity carbons.
* **Pore Size:** Adjust this to see how narrow pores might restrict ion movement.
* **Conductivity:** Simulate different electrolyte concentrations.

## 2. Analyzing GCD (Charge-Discharge)
The **GCD tab** is the primary way to calculate the energy capacity of your material.

1. Select **GCD** in the sidebar.
2. Adjust the **Current Density**. 
3. Observe the discharge slope. A longer, flatter slope indicates higher energy storage.
4. Check the **Specific Capacitance** metric to see the exact F/g value predicted by the LSTM.



## 3. Analyzing CV (Cyclic Voltammetry)
The **CV tab** allows you to study the "kinetics" or the speed of your material.

1. Switch to the **CV Analysis** tab.
2. Move the **Scan Rate** slider (e.g., from 5 mV/s to 100 mV/s).
3. Observe the shape of the loop. A perfect rectangle indicates an ideal capacitor.
4. **Reference Comparison:** Click "📌 Set as Reference" at a low scan rate. Then, increase the scan rate to see how the "tilt" (resistance) increases compared to your baseline.



## 4. Exporting Data for Publication
SuperCapsim-X is built for researchers. Once you are happy with a simulation:

* **Save Figures:** Click "🖼️ Save Figure (PNG)" to download a 300 DPI image ready for a PowerPoint or a Journal manuscript.
* **Export Raw Data:** Click "📥 Download CSV" to get the raw numbers. You can import these into OriginPro or Excel for further custom plotting.

## 5. Verifying Authorship
At the bottom of the interface, you will always see the official footer:
> **SuperCapsim-X © 2026 | Created by Zakari Abdullahi**

---
*For technical support or feature requests, please refer to the `CONTRIBUTING.md` file.*