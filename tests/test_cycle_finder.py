"""Unit tests for triangular cycle discovery."""

from app.strategies.cycle_finder import find_triangular_cycles


class TestCycleFinder:
    def test_discovers_multiple_valid_cycles_without_duplicates(self) -> None:
        symbols = [
            "BTC/USDT",
            "ETH/BTC",
            "ETH/USDT",
            "BNB/USDT",
            "BNB/BTC",
            # Duplicate symbol should not produce duplicate cycles
            "btc/usdt",
            "ETH/USDT",
        ]
        cycles = find_triangular_cycles("Binance", symbols, start_asset="USDT")

        # Expected 4 directed cycles:
        # 1. USDT -> BTC -> ETH -> USDT
        # 2. USDT -> ETH -> BTC -> USDT
        # 3. USDT -> BTC -> BNB -> USDT
        # 4. USDT -> BNB -> BTC -> USDT
        assert len(cycles) == 4
        paths = {c.path for c in cycles}
        assert paths == {
            "USDT -> BTC -> ETH -> USDT",
            "USDT -> ETH -> BTC -> USDT",
            "USDT -> BTC -> BNB -> USDT",
            "USDT -> BNB -> BTC -> USDT",
        }
        assert all(c.exchange == "binance" for c in cycles)
        assert all(c.start_asset == "USDT" for c in cycles)
        assert all(len(set(c.symbols)) == 3 for c in cycles)

    def test_supports_arbitrary_non_btc_eth_usdt_assets(self) -> None:
        symbols = ["SOL/INR", "AVAX/SOL", "AVAX/INR"]
        cycles = find_triangular_cycles("kraken", symbols, start_asset="INR")
        assert len(cycles) == 2
        paths = {c.path for c in cycles}
        assert paths == {
            "INR -> SOL -> AVAX -> INR",
            "INR -> AVAX -> SOL -> INR",
        }

    def test_handles_missing_trading_pair_safely(self) -> None:
        symbols = ["BTC/USDT", "ETH/USDT"]  # Missing ETH/BTC
        cycles = find_triangular_cycles("binance", symbols, start_asset="USDT")
        assert cycles == []

    def test_ignores_malformed_symbols(self) -> None:
        symbols = ["BTCUSDT", "ETH/USDT", "BAD/PAIR/EXTRA", "BTC/BTC", ""]
        cycles = find_triangular_cycles("binance", symbols, start_asset="USDT")
        assert cycles == []

    def test_leg_directions_match_market_conventions(self) -> None:
        symbols = ["BTC/USDT", "ETH/BTC", "ETH/USDT"]
        cycles = find_triangular_cycles("binance", symbols, start_asset="USDT")
        by_path = {c.path: c for c in cycles}

        c1 = by_path["USDT -> BTC -> ETH -> USDT"]
        assert [(l.symbol, l.direction) for l in c1.legs] == [
            ("BTC/USDT", "buy_base"),   # spend USDT -> buy BTC on ask
            ("ETH/BTC", "buy_base"),    # spend BTC -> buy ETH on ask
            ("ETH/USDT", "sell_base"),  # sell ETH -> receive USDT on bid
        ]

        c2 = by_path["USDT -> ETH -> BTC -> USDT"]
        assert [(l.symbol, l.direction) for l in c2.legs] == [
            ("ETH/USDT", "buy_base"),   # spend USDT -> buy ETH on ask
            ("ETH/BTC", "sell_base"),   # sell ETH -> receive BTC on bid
            ("BTC/USDT", "sell_base"),  # sell BTC -> receive USDT on bid
        ]
