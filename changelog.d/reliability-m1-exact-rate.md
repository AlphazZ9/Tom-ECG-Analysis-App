### Results
- **`.mat` files keep their exact sampling rate.** A rate that is not whole (sample interval of 972 µs: 1028.807 Hz) was rounded to 1029 Hz, so times ran 0.7 s short per hour and HR read 0.02 % high. The signal is now resampled to a round rate (1000 Hz), as already done for `.smr` files. Files at a whole rate do not change.
- A session saved before on such a file opens with its signal, peaks and results as they were. Detect Peaks and Analyze again to get the exact times.
