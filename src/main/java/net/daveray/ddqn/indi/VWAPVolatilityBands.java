package net.daveray.ddqn.indi;

import net.daveray.ddqn.util.Candlestick;
import java.util.List;

/**
 * Calculates responsive standard deviation volatility bands anchored 
 * directly to the Overnight VWAP as the structural center line.
 */
public record VWAPVolatilityBands(
    double currentPrice,
    double overnightVwap,
    double standardDeviation
) {
    /**
     * Factory method to calculate volume-weighted variance away from the VWAP mean.
     */
    public static VWAPVolatilityBands calculate(List<Candlestick> candlesticks, double currentVwap) {
        if (candlesticks == null || candlesticks.isEmpty()) {
            return new VWAPVolatilityBands(0.0, currentVwap, 0.0);
        }
        
        double currentPrice = candlesticks.get(candlesticks.size() - 1).close();
        double sumSquaredDeviations = 0.0;
        double totalVolume = 0.0;

        for (Candlestick candlestick : candlesticks) {
            double volume = candlestick.volume(); 
            if (volume <= 0) volume = 1.0; 
            
            double deviation = candlestick.close() - currentVwap;
            sumSquaredDeviations += (deviation * deviation) * volume;
            totalVolume += volume;
        }

        double variance = sumSquaredDeviations / totalVolume;
        return new VWAPVolatilityBands(currentPrice, currentVwap, Math.sqrt(variance));
    }

    public double getUpper2SD() { return overnightVwap + (2.0 * standardDeviation); }
    public double getLower2SD() { return overnightVwap - (2.0 * standardDeviation); }

    /**
     * Outputs a clean, normalized coordinate state to feed the bot's input tensors.
     */
    public double getRegimeZoneToken() {
        if (currentPrice <= getLower2SD()) return -2.0; // Exhausted Floor (Pivot Long)
        if (currentPrice >= getUpper2SD()) return  2.0; // Exhausted Ceiling (Take Profit)
        return 0.0; 
    }
}
