### Results
- **Wavelet (CWT) detection: the beats of real recordings too.** On real
  1 kHz recordings it still missed 6 % of the beats (up to half on some):
  the R was placed on the steep rebound after the S wave (~7 ms late), whose
  small prominence then failed the threshold, and its score cut, rescued
  only by the shape of the average beat, still dropped true beats. The R is
  now the highest point near the QRS, and a candidate under the score cut is
  kept when it has the energy of a beat. 300 s of the 7 worst recordings:
  beats found 49–93 % → 99.4–100 %, no extra peak. **Re-detect** recordings
  whose peaks were found with Wavelet.
