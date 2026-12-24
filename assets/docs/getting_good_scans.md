# Getting Good Scans

Follow these checks before running a wireless microphone coordination scan.

## 1. Use fixed attenuation
- Do **not** leave attenuation on Auto during a recording or segmented scan. Auto attenuation can shift mid-sweep and create false level steps between segments.
- Start at **0 dB fixed attenuation** with **LNA Off** when checking a new antenna feed or distribution output.
- The tinySA Ultra family maximum safe input is **+6 dBm** at 0 dB attenuation (**+10 dBm** on the original tinySA Basic). If any measured peak approaches **0 dBm**, disconnect immediately and add an external inline attenuator (for example, 10 dB or 20 dB) and enter that value in the **Offset** field.
- Always check amplified antenna distribution outputs before turning on the built-in LNA.

## 2. Capture enough Max Hold time
- Wireless microphones, two-way radios, and digital bursts come and go.
- Record **Max Hold** for at least **3 to 5 minutes** for reliable coordination scans.
- On segmented scans, Pedestal checks segment overlaps across multiple passes. Recording at least 3 full passes ensures the overlap check can reach a final pass or fail verdict.

## 3. Scan each antenna zone separately
- Take a separate labeled scan for each antenna feed you coordinate (for example, `Fin A output`, `Fin B output`, `Stage whip`, or `House RF`).
- Record the **Label**, **Antenna**, and **Location** in the Record or Export dialog so every file and `.meta.json` sidecar stays traceable.

## 4. Check the noise floor and segment joins
- An unexpectedly high noise floor can indicate a damaged cable, broadband amplifier overload, or excessive LNA gain.
- On segmented scans, keep the **RBW** matched to the step size (for example, 100 kHz RBW with 100 kHz or 25 kHz step).
- If adjacent segments consistently disagree by more than **3 dB**, re-scan before exporting for coordination.

## 5. Verify your analyzer before critical shows
- Run **Device > Verify this unit...** periodically and after firmware updates.
- The guided check tests the built-in CAL output against the model profile target (for example, 30.000 MHz at -35.6 dBm on tinySA Ultra/Ultra+).
- After a passing check, consider running the optional **2-minute internal spur map** with a 50 ohm terminator on RF so Pedestal marks known internal spurs on the plot and labels them as `likely internal` in Signal List exports.

## 6. Reconnect the antenna after verification
- Always remove the CAL-to-RF jumper cable (or 50 ohm terminator) and reconnect your antenna before resuming scans.
- If the first sweep after verification on a TV-grid preset shows no signal more than 10 dB above the noise floor, Pedestal RF displays a reminder banner asking whether the antenna is connected.
