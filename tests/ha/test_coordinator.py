from datetime import timedelta
from unittest.mock import patch

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.helpers import issue_registry as ir

from custom_components.ml_pv_forecast.const import DOMAIN
from custom_components.ml_pv_forecast.core.weather import OpenMeteoError, OpenMeteoLimit
from custom_components.ml_pv_forecast.frontend import CARD_URL

from .conftest import setup_plant


async def fail(**_):
    raise OpenMeteoError("down")


@pytest.mark.slow
async def test_setup_trains_and_forecasts(recorder_mock, hass, open_meteo):
    entry = await setup_plant(hass, open_meteo)
    assert entry.state is ConfigEntryState.LOADED
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    assert plant.model is not None and plant.status in ("learning", "ready")
    assert plant.plant_id in coordinator.data and "total" in coordinator.data
    assert coordinator.data["total"].energy(0, 2**40)[1] > 0


async def test_open_meteo_down_at_startup_retries(recorder_mock, hass, open_meteo):
    open_meteo.forecast.side_effect = fail
    entry = await setup_plant(hass, open_meteo)
    assert entry.state is ConfigEntryState.SETUP_RETRY
    # Home Assistant's start waits for this first forecast: it must not wait for Open-Meteo
    assert open_meteo.forecast.call_args.kwargs == {"patient": False}


async def test_card_is_served_while_setup_is_retrying(recorder_mock, hass, hass_client, open_meteo):
    # Without the card a dashboard shows "Configuration error" until Open-Meteo answers again.
    open_meteo.forecast.side_effect = fail
    entry = await setup_plant(hass, open_meteo)
    assert entry.state is ConfigEntryState.SETUP_RETRY
    client = await hass_client()
    resp = await client.get(CARD_URL)
    assert resp.status == 200


async def test_later_forecasts_wait_for_open_meteo(recorder_mock, hass, open_meteo):
    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    coordinator.weather_fetched_at -= timedelta(hours=2)
    await coordinator.async_refresh()
    assert open_meteo.forecast.call_args.kwargs == {"patient": True}


async def test_open_meteo_down_later_keeps_forecast_and_raises_issue(
    recorder_mock, hass, open_meteo
):
    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    before = coordinator.data
    coordinator.weather_fetched_at -= timedelta(hours=2)
    open_meteo.forecast.side_effect = fail
    await coordinator.async_refresh()
    assert coordinator.last_update_success and coordinator.data.keys() == before.keys()
    coordinator._weather_failing_since -= timedelta(hours=4)
    await coordinator.async_refresh()
    assert ir.async_get(hass).async_get_issue(DOMAIN, "open_meteo_unreachable") is not None


async def test_no_training_starts_while_setup_is_retrying(recorder_mock, hass, open_meteo):
    open_meteo.forecast.side_effect = fail
    with patch("custom_components.ml_pv_forecast.coordinator.MlPvCoordinator.async_train") as train:
        entry = await setup_plant(hass, open_meteo)
    assert entry.state is ConfigEntryState.SETUP_RETRY
    train.assert_not_called()


async def test_plant_added_during_setup_is_picked_up(recorder_mock, hass, open_meteo):
    import asyncio

    from homeassistant.config_entries import ConfigSubentry

    release = asyncio.Event()
    weather = open_meteo.forecast.side_effect

    async def slow_forecast(**kwargs):
        await release.wait()
        return await weather(**kwargs)

    open_meteo.forecast.side_effect = slow_forecast
    hass.states.async_set(
        "sensor.balcony", "0", {"unit_of_measurement": "W", "state_class": "measurement"}
    )
    setup = hass.async_create_task(setup_plant(hass, open_meteo))
    try:
        async with asyncio.timeout(30):  # wait until setup blocks on the first weather fetch
            while not open_meteo.forecast.called:
                await asyncio.sleep(0.05)
        entry = hass.config_entries.async_entries(DOMAIN)[0]
        assert entry.state is ConfigEntryState.SETUP_IN_PROGRESS
        hass.config_entries.async_add_subentry(
            entry,
            ConfigSubentry(
                data={"name": "Balcony", "entities": ["sensor.balcony"]},
                subentry_type="plant",
                title="Balcony",
                unique_id=None,
            ),
        )
    finally:
        release.set()
    entry = await setup
    await hass.async_block_till_done(wait_background_tasks=True)
    names = {p.name for p in entry.runtime_data.plants.values()}
    assert names == {"Roof", "Balcony"}


async def test_briefly_missing_sensor_raises_no_repair(recorder_mock, hass, open_meteo):
    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    issue_id = f"entity_{plant.plant_id}"
    attributes = dict(hass.states.get("sensor.pv").attributes)
    hass.states.async_remove("sensor.pv")  # e.g. its integration is still starting
    await coordinator.async_refresh()
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is None
    # the forecast goes on without the live correction; the total must not lose the plant
    assert plant.plant_id in coordinator.data and coordinator.data[plant.plant_id].ratio is None
    assert "total" in coordinator.data
    hass.states.async_set("sensor.pv", "0", attributes)
    await coordinator.async_refresh()
    assert plant.status in ("ready", "learning") and plant.plant_id in coordinator.data


async def test_sensor_missing_for_long_raises_repair(recorder_mock, hass, open_meteo):
    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    hass.states.async_remove("sensor.pv")
    await coordinator.async_refresh()
    plant.problem_since -= timedelta(minutes=31)
    await coordinator.async_refresh()
    assert ir.async_get(hass).async_get_issue(DOMAIN, f"entity_{plant.plant_id}") is not None


@pytest.mark.slow
async def test_plant_without_model_trains_once_its_sensor_is_back(recorder_mock, hass, open_meteo):
    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    # State after a start-up where the sensor did not exist yet and training failed.
    plant.model, plant.status, plant.error = None, "learning", "sensor.pv: missing"
    plant.retry_at = None
    await coordinator.async_refresh()
    await hass.async_block_till_done(wait_background_tasks=True)
    assert plant.model is not None and plant.error is None


@pytest.mark.slow
async def test_retrain_service_trains_named_or_all_plants(recorder_mock, hass, open_meteo):
    entry = await setup_plant(hass, open_meteo)
    plant = next(iter(entry.runtime_data.plants.values()))
    before = plant.model
    await hass.services.async_call(DOMAIN, "retrain", {"plant": "Roof"}, blocking=True)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert plant.model is not before
    with patch("custom_components.ml_pv_forecast.coordinator.MlPvCoordinator.async_train") as train:
        await hass.services.async_call(DOMAIN, "retrain", {}, blocking=True)
        await hass.async_block_till_done(wait_background_tasks=True)
    assert train.call_count == 1


async def test_unloading_stops_a_running_training(recorder_mock, hass, open_meteo):
    from custom_components.ml_pv_forecast.core.gbm import Cancelled

    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    before = plant.model
    seen = []

    def cancelled(*args):
        seen.append(args[-1])  # the stop check handed to training
        raise Cancelled

    with patch("custom_components.ml_pv_forecast.coordinator.train_plant", cancelled):
        await coordinator.async_train(plant.plant_id)
    assert plant.model is before and plant.error is None
    assert not ir.async_get(hass).async_get_issue(DOMAIN, f"training_{plant.plant_id}")
    assert seen and not seen[0]()
    await hass.config_entries.async_unload(entry.entry_id)
    assert seen[0]()


async def test_open_meteo_limit_in_training_waits_without_repair(recorder_mock, hass, open_meteo):
    from homeassistant.util import dt as dt_util

    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    plant.model, plant.status = None, "learning"  # as on a first start

    async def limited(*args, **kwargs):
        raise OpenMeteoLimit("Hourly API request limit exceeded", daily=False)

    open_meteo.history_leads.side_effect = limited
    await coordinator.async_train(plant.plant_id)
    assert not ir.async_get(hass).async_get_issue(DOMAIN, f"training_{plant.plant_id}")
    assert plant.status == "learning" and "limit" in plant.error
    now = dt_util.utcnow()
    next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    assert next_hour <= plant.retry_at <= next_hour + timedelta(minutes=10)


async def test_open_meteo_failing_in_training_raises_repair_only_after_a_day(
    recorder_mock, hass, open_meteo
):
    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    plant.model, plant.status = None, "learning"  # as on a first start
    issue_id = f"training_{plant.plant_id}"

    async def down(*args, **kwargs):
        raise OpenMeteoError("HTTP 502")

    open_meteo.history_leads.side_effect = down
    await coordinator.async_train(plant.plant_id)
    assert not ir.async_get(hass).async_get_issue(DOMAIN, issue_id)
    assert plant.status == "learning"
    plant.train_failing_since -= timedelta(days=1, minutes=1)
    await coordinator.async_train(plant.plant_id)
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is not None
    assert plant.status == "error"


async def test_plants_train_one_after_another(recorder_mock, hass, open_meteo):
    # Parallel trainings would each download the whole weather history: the second plant must
    # find it in the cache, or several plants exceed Open-Meteo's hourly limit together.
    import asyncio
    from dataclasses import replace

    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    other = replace(plant, plant_id="other", name="Other", lock=asyncio.Lock())
    coordinator.plants["other"] = other
    running, most = 0, 0

    async def download(*args, **kwargs):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.05)
        running -= 1
        raise OpenMeteoError("stop here")

    open_meteo.history_leads.side_effect = download
    await asyncio.gather(
        coordinator.async_train(plant.plant_id), coordinator.async_train(other.plant_id)
    )
    del coordinator.plants["other"]
    assert open_meteo.history_leads.call_count >= 2 and most == 1


async def test_retrain_service_rejects_unknown_plant(recorder_mock, hass, open_meteo):
    import pytest
    from homeassistant.exceptions import ServiceValidationError

    await setup_plant(hass, open_meteo)
    with pytest.raises(ServiceValidationError):
        await hass.services.async_call(DOMAIN, "retrain", {"plant": "Nope"}, blocking=True)


async def test_recent_actuals_are_backfilled_from_short_term_statistics(
    recorder_mock, hass, open_meteo
):
    import numpy as np
    from homeassistant.util import dt as dt_util

    midnight = int(dt_util.start_of_local_day().timestamp())
    five_min = midnight + 6 * 3600 + np.arange(12) * 300  # 06:00–07:00 local
    real = __import__("custom_components.ml_pv_forecast.coordinator", fromlist=["x"])
    original = real.async_production

    async def fake_production(hass_, entity_ids, start, end, period):
        if period == "5minute" and end - start > timedelta(hours=3):
            return five_min, np.full(12, 25.0)
        return await original(hass_, entity_ids, start, end, period)

    with patch.object(real, "async_production", fake_production):
        entry = await setup_plant(hass, open_meteo)
        await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data
    plant_id = next(iter(coordinator.plants))
    for key in (plant_id, "total"):
        times, wh = await hass.async_add_executor_job(
            coordinator.archive.actuals, key, midnight, midnight + 86400
        )
        assert len(times) == 4 and wh.tolist() == [75.0] * 4


async def test_day_factor_compares_today_so_far_with_the_forecast(recorder_mock, hass, open_meteo):
    import numpy as np
    from homeassistant.util import dt as dt_util

    from custom_components.ml_pv_forecast.core.pipeline import PlantForecast

    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    midnight = int(dt_util.start_of_local_day().timestamp())
    quarters = midnight + np.arange(96) * 900
    raw = np.full((96, 3), 100.0)
    coordinator.data[plant.plant_id] = PlantForecast(
        plant.plant_id, midnight, quarters[::4], raw[::4] * 4, quarters, raw, raw.copy()
    )
    coordinator.actual_today[plant.plant_id] = (quarters[:24], np.full(24, 150.0))
    day = coordinator._day_factor(plant, midnight)
    assert day.ratio == pytest.approx(1.5)
    assert day.share == pytest.approx(0.25)
    assert (day.weight, day.tau) == (plant.day_weight, plant.day_tau)
    coordinator.actual_today[plant.plant_id] = (quarters[:0], np.zeros(0))
    assert coordinator._day_factor(plant, midnight) is None  # nothing measured yet today


async def test_band_is_calibrated_from_the_morning_curves(recorder_mock, hass, open_meteo):
    from datetime import timedelta as td

    import numpy as np
    from homeassistant.util import dt as dt_util

    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    assert plant.band == (1.0, 1.0)
    rng = np.random.default_rng(0)
    cap = plant.model.capacity
    for back in range(1, 15):
        day = dt_util.now().date() - td(days=back)
        start = int(dt_util.start_of_local_day(day).timestamp())
        quarters = start + np.arange(96) * 900
        sun = (np.arange(96) >= 32) & (np.arange(96) < 64)
        p50 = np.where(sun, 0.1 * cap, 0.0)  # Wh per quarter
        curve = [[int(t), 0.95 * v, v, 1.05 * v] for t, v in zip(quarters, p50, strict=True)]
        actual = np.maximum(p50 * (1 + rng.normal(0, 0.2, 96)), 0.0)
        await hass.async_add_executor_job(
            coordinator.archive.save_curve, plant.plant_id, day.isoformat(), curve
        )
        await hass.async_add_executor_job(
            coordinator.archive.add_actuals, plant.plant_id, quarters, actual
        )
    await coordinator.async_evaluate(dt_util.utcnow())
    assert plant.band[0] > 1.5 and plant.band[1] > 1.5  # a +-5 % band is far too narrow
    await coordinator.async_refresh()
    fc = coordinator.data[plant.plant_id]
    assert (
        (fc.quarter[:, 2] - fc.quarter[:, 1])
        >= (fc.quarter_raw[:, 2] - fc.quarter_raw[:, 1]) - 1e-6
    ).all()


def test_morning_forecast_only_frozen_in_the_morning():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from custom_components.ml_pv_forecast.coordinator import MORNING_UNTIL_HOUR, should_freeze

    tz = ZoneInfo("Europe/Berlin")
    assert should_freeze(datetime(2026, 10, 12, 6, 0, tzinfo=tz), None)
    assert not should_freeze(datetime(2026, 10, 12, 4, 0, tzinfo=tz), None)
    assert not should_freeze(datetime(2026, 10, 12, MORNING_UNTIL_HOUR, 0, tzinfo=tz), None)
    assert not should_freeze(datetime(2026, 10, 12, 6, 0, tzinfo=tz), "2026-10-12")


@pytest.mark.slow
@pytest.mark.all_variants
async def test_variants_option_off_trains_only_the_standard(recorder_mock, hass, open_meteo):
    from custom_components.ml_pv_forecast.const import CONF_VARIANTS

    entry = await setup_plant(hass, open_meteo, variants=True)
    assert len(next(iter(entry.runtime_data.plants.values())).variant_scores) == 4
    hass.config_entries.async_update_entry(entry, options={**entry.options, CONF_VARIANTS: False})
    await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    await coordinator.async_train(plant.plant_id)
    assert plant.model.variant == "standard"
    assert set(plant.variant_scores) == {"standard"}


def test_nightly_runs_are_spread_over_the_night():
    # At one shared time every installation asked Open-Meteo in the same second (#4).
    from custom_components.ml_pv_forecast.coordinator import WEEKLY_AFTER_NIGHTLY, nightly_time

    def seconds(t):
        return t["hour"] * 3600 + t["minute"] * 60 + t["second"]

    times = [seconds(nightly_time(f"entry{i}")) for i in range(200)]
    assert all(3600 <= t < 3 * 3600 + 1800 for t in times)  # 01:00 to 03:30
    assert len(set(times)) > 150  # spread, not bunched
    assert seconds(nightly_time("entry1")) == seconds(nightly_time("entry1"))  # fixed per entry
    later = seconds(nightly_time("entry1", WEEKLY_AFTER_NIGHTLY))
    assert later - seconds(nightly_time("entry1")) == WEEKLY_AFTER_NIGHTLY.total_seconds()


@pytest.mark.slow
async def test_failed_training_with_a_model_is_retried(recorder_mock, hass, open_meteo):
    # Before, a plant that had a model was only trained again the next night (#4).
    entry = await setup_plant(hass, open_meteo)
    coordinator = entry.runtime_data
    plant = next(iter(coordinator.plants.values()))
    before = plant.model
    working = open_meteo.history_leads.side_effect

    async def busy(*args, **kwargs):
        raise OpenMeteoError("HTTP 429 Too many concurrent requests")

    open_meteo.history_leads.side_effect = busy
    await coordinator.async_train(plant.plant_id)
    assert plant.model is before and plant.train_failing_since is not None
    assert plant.retry_at is not None

    open_meteo.history_leads.side_effect = working
    await coordinator.async_refresh()  # not due yet
    await hass.async_block_till_done(wait_background_tasks=True)
    assert plant.train_failing_since is not None

    plant.retry_at -= timedelta(hours=2)
    await coordinator.async_refresh()
    await hass.async_block_till_done(wait_background_tasks=True)
    assert plant.train_failing_since is None and plant.error is None
    assert plant.model is not before
