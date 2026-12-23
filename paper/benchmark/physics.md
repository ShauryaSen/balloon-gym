# The powered balloon compared with BLE

`physics="powered"` re-implements the balloon of Google's Balloon Learning Environment (BLE). We drove BLE's own `Balloon`
class (commit `72082fe`, source unmodified) and BalloonGym's with the same commands in still air and compared the traces.
Results are in `physics.json`; the script is `../run_scripts/powered_balloon/physics.py`.

**Setup.** Three launches, seven command sequences each, 48 hours in 3-minute steps of eighteen 10-second substeps:

- Launches: 5N 30E at 9,000 Pa on July 1; 8S 100E at 7,000 Pa on January 15; 0N 110W at 11,000 Pa on April 10.
- Commands: always stay, always up, always down, two-hour blocks of down, stay and up, and three random sequences.
- BLE draws its atmosphere and upwelling infrared at random. Both were fixed to BalloonGym's values: the midpoint of
  BLE's two lapse-rate profiles and 250 W/m2.

**Difference over the 21 runs:**

| Variable | Median RMS | Largest RMS | Largest difference |
|---|---|---|---|
| Altitude (m) | 12.4 | 53.3 | 299 |
| Pressure (Pa) | 15.1 | 95.7 | 596 |
| Superpressure (Pa) | 11.9 | 31.8 | 199 |
| Battery (Wh) | 16.0 | 53.9 | 180 |
| Air in the ballonet (mol) | 15.0 | 92.3 | 530 |
| Gas temperature (K) | 0.28 | 0.73 | 4.6 |
| Solar elevation (degrees) | 0.76 | 1.92 | 2.70 |

After the safety layers, both apply the same action on 99.94% of steps. No balloon failed in either simulator, so the
comparison does not test how failures are handled.

**Known differences from BLE:**

- The sun's position uses a simpler formula, without the equation of time or refraction. It accounts for about half of the
  remaining altitude difference, and moves sunrise and sunset by up to 15 minutes.
- Sunrise for the power safety layer is computed at every step. BLE searches for it once and adds whole days.
- Buoyancy and convection use the ambient temperature at the current pressure. BLE uses that of the previous substep.
- The wind is read at every substep. BLE holds the wind from the start of the step and flies on a flat plane.
- BLE's atmosphere and infrared vary between episodes; BalloonGym's are fixed.
- BalloonGym uses 32-bit floats and BLE 64-bit.

**Pump efficiency.** BLE stores 52 efficiencies laid out as four rows of thirteen, but `scipy.interpolate.interp2d` reads
them as thirteen pressure ratios by four powers. BalloonGym uses the values BLE's balloon actually flies with.
