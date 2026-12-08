from __future__ import annotations

import unittest

from granary_spoil_stat.bin_sensor_ingestor import (
    AssayReceiptInput,
    BinSensorIngestor,
    ChannelQuality,
    GrainType,
    IngestorError,
    RawTelemetryInput,
)


class TestBinSensorIngestor(unittest.TestCase):
    def test_three_state_missingness_classification(self) -> None:
        ing = BinSensorIngestor()
        rec = ing.ingest_telemetry(
            RawTelemetryInput(
                bin_id="BIN-01",
                grain_type="wheat",
                event_ts=1000.0,
                temp_raw=21.5,
                temp_unit="C",
                moisture_raw="N/A",
                moisture_unit="pct",
                co2_raw=-999.0,
                co2_unit="ppm",
            )
        )
        self.assertEqual(rec.temp.quality, ChannelQuality.OBSERVED)
        self.assertEqual(rec.moisture.quality, ChannelQuality.MISSING_NOT_MEASURED)
        self.assertEqual(rec.co2.quality, ChannelQuality.SENSOR_STUCK_SENTINEL)
        self.assertIsNone(rec.moisture.raw_value)
        self.assertIsNone(rec.co2.raw_value)
        self.assertEqual(rec.missing_count, 1)
        self.assertEqual(rec.fault_count, 1)

    def test_frozen_probe_detected_when_sibling_channel_moves(self) -> None:
        ing = BinSensorIngestor(stuck_run_threshold=4)
        last = None
        for idx in range(5):
            last = ing.ingest_telemetry(
                RawTelemetryInput(
                    bin_id="BIN-FZ",
                    grain_type="corn",
                    event_ts=2000.0 + idx * 60.0,
                    temp_raw=18.0 + idx * 1.1,
                    moisture_raw=13.2,
                    co2_raw=620.0 + idx * 45.0,
                )
            )
        assert last is not None
        self.assertEqual(last.moisture.quality, ChannelQuality.SENSOR_STUCK_SENTINEL)
        self.assertIn("frozen_probe_run", last.moisture.reason)
        self.assertEqual(last.temp.quality, ChannelQuality.OBSERVED)

    def test_causal_slicing_blocks_future_arrival_and_event_leakage(self) -> None:
        ing = BinSensorIngestor()
        ing.ingest_telemetry(
            RawTelemetryInput("BIN-C", "wheat", event_ts=1000.0, arrival_ts=1010.0, temp_raw=19.0, moisture_raw=12.5, co2_raw=600.0)
        )
        # Occurred before t=1200, but arrived late at t=5000 -> MUST NOT appear at as_of_ts=1500
        ing.ingest_telemetry(
            RawTelemetryInput("BIN-C", "wheat", event_ts=1100.0, arrival_ts=5000.0, temp_raw=32.0, moisture_raw=17.0, co2_raw=3000.0)
        )
        # Occurred after t=1500
        ing.ingest_telemetry(
            RawTelemetryInput("BIN-C", "wheat", event_ts=1800.0, arrival_ts=1805.0, temp_raw=20.0, moisture_raw=13.0, co2_raw=650.0)
        )
        at_1500 = ing.causal_telemetry("BIN-C", as_of_ts=1500.0)
        self.assertEqual(len(at_1500), 1)
        self.assertEqual(at_1500[0].event_ts, 1000.0)

        at_5500 = ing.causal_telemetry("BIN-C", as_of_ts=5500.0)
        self.assertEqual([r.event_ts for r in at_5500], [1000.0, 1100.0, 1800.0])

    def test_causal_assay_isolation_and_retraction_filter(self) -> None:
        ing = BinSensorIngestor()
        ing.register_assay(
            AssayReceiptInput("A1", "BIN-L", "rice", 1000.0, 1500.0, 5e4, 4.0, False, 0.4)
        )
        ing.register_assay(
            AssayReceiptInput("A2", "BIN-L", "rice", 1200.0, 4800.0, 3e5, 22.0, True, 0.2)
        )
        self.assertEqual([a.assay_id for a in ing.causal_assays(as_of_ts=2000.0, bin_id="BIN-L")], ["A1"])
        self.assertEqual([a.assay_id for a in ing.causal_assays(as_of_ts=5000.0, bin_id="BIN-L")], ["A1", "A2"])
        ing.mark_assay_retracted("A2", reason="contaminated")
        self.assertEqual([a.assay_id for a in ing.causal_assays(as_of_ts=5000.0, bin_id="BIN-L")], ["A1"])

    def test_rejects_arrival_before_event_and_invalid_units(self) -> None:
        ing = BinSensorIngestor()
        with self.assertRaises(IngestorError):
            ing.ingest_telemetry(RawTelemetryInput("BIN-E", "wheat", event_ts=2000.0, arrival_ts=1999.0))
        with self.assertRaises(IngestorError):
            ing.ingest_telemetry(RawTelemetryInput("BIN-E", "wheat", event_ts=2000.0, temp_raw=20.0, temp_unit="rankine"))
        with self.assertRaises(IngestorError):
            GrainType.parse("barley")

    def test_hardware_out_of_range_values_marked_as_sentinel_fault(self) -> None:
        ing = BinSensorIngestor()
        rec = ing.ingest_telemetry(
            RawTelemetryInput(
                bin_id="BIN-OOR",
                grain_type="soybean",
                event_ts=3000.0,
                temp_raw=260.0,
                temp_unit="C",
                moisture_raw=11.5,
                moisture_unit="pct",
                co2_raw=float("nan"),
                co2_unit="ppm",
            )
        )
        self.assertEqual(rec.temp.quality, ChannelQuality.SENSOR_STUCK_SENTINEL)
        self.assertEqual(rec.moisture.quality, ChannelQuality.OBSERVED)
        self.assertEqual(rec.co2.quality, ChannelQuality.MISSING_NOT_MEASURED)
        summary = ing.quarantine_summary()
        self.assertEqual(summary["fault_channels"], 1)
        self.assertEqual(summary["missing_channels"], 1)


if __name__ == "__main__":
    unittest.main()
