package net.daveray.ddqn.util;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.logging.Logger;
import java.util.stream.IntStream;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;


public abstract class CandleHelper {
    private static final Logger logger = Logger.getLogger(CandleHelper.class.getName());
	private static final ObjectMapper mapper = new ObjectMapper();
	

	public static List<Candlestick> parseValidCandles(String jsonString) {
		List<Candlestick> candlesticks;
		YahooResponse data;
		Result result;
		Quote quote;
		int totalElements;

		try {
			data = mapper.readValue(jsonString, YahooResponse.class);

			// Guard against empty or malformed responses
			if (data == null || data.chart() == null || data.chart().result() == null
					|| data.chart().result().isEmpty()) {
				return List.of();
			}

			result = data.chart().result().get(0);
			if (result.timestamp() == null || result.indicators() == null || result.indicators().quote() == null
					|| result.indicators().quote().isEmpty()) {
				return List.of();
			}

			quote = result.indicators().quote().get(0);
			totalElements = result.timestamp().size();

			candlesticks = IntStream.range(0, totalElements)
					.filter(i -> result.timestamp().get(i) != null && quote.open().get(i) != null
							&& quote.high().get(i) != null && quote.low().get(i) != null && quote.close().get(i) != null
							&& quote.volume().get(i) != null && quote.volume().get(i) > 0L)
					.mapToObj(i -> new Candlestick(TimeUtil.getTimestamp(result.timestamp().get(i)),
							quote.open().get(i), quote.high().get(i), quote.low().get(i), quote.close().get(i),
							quote.volume().get(i)))
					.toList();
			
			return candlesticks;
			
		} catch (JsonProcessingException e) {
			System.err.println("parseValidCandles > JsonProcessingException: " + e.getMessage());
			throw new RuntimeException("parseValidCandles > JsonProcessingException: " + e.getMessage(), e);
		}
	}
    
	public static Candlestick forwardFillCandle(String jsonString) {
		final ObjectMapper mapper = new ObjectMapper();
		Candlestick candlestick;
		YahooResponse data;
		Result result;
		Quote quote;
		int totalElements;

		try {
			data = mapper.readValue(jsonString, YahooResponse.class);

			// 2. Extract arrays cleanly without manual path navigation strings
			result = data.chart().result().get(0);
			quote = result.indicators().quote().get(0);
			totalElements = result.timestamp().size();

			// 3. Use your optimized 2-candle stream logic to get the final object
			candlestick = IntStream.range(totalElements - 2, totalElements)
					.filter(i -> result.timestamp().get(i) != null && quote.open().get(i) != null
							&& quote.high().get(i) != null && quote.low().get(i) != null && quote.close().get(i) != null
							&& quote.volume().get(i) != null && quote.volume().get(i) > 0L)
					.mapToObj(i -> new Candlestick(TimeUtil.getTimestamp(result.timestamp().get(i)),
							quote.open().get(i), quote.high().get(i), quote.low().get(i), quote.close().get(i),
							quote.volume().get(i)))
					.reduce((previous, current) -> {
						logger.fine(String.format("Candlestick previous:%s , current:%s", previous, current));
						// If current close mapping hit a JSON null literal slot
						if (quote.close().get(totalElements - 1) == null) {
//							double fill = previous.close();
//							return new Candlestick(current.timestamp(), fill, fill, fill, fill, 0L);
							return previous;
						}
						return current;
					}).orElse(null);

			return candlestick;

		} catch (JsonProcessingException e) {
			System.err.println("forwardFillCandle > JsonProcessingException: " + e.getMessage());
			throw new RuntimeException("forwardFillCandle > JsonProcessingException: " + e.getMessage());
		}
	}

	public static Candlestick newCandlestick(String timestamp, double open, double high, 
										double low, double close, long volume) {
		Candlestick candlestick = new Candlestick(timestamp, open, high, low, close, volume);
		return candlestick;
	}

	public static Candlestick newCandlestick(String timestamp, Bar1M bar5M) {
		Candlestick candlestick = new Candlestick(timestamp, bar5M.open, bar5M.high, bar5M.low, 
										bar5M.close, Double.valueOf(bar5M.volume).longValue());
		return candlestick;
	}

	/**
	 * returns a new RiskManagedMultiTimeframeMarketEnv.Bar1M derived from a Candlestick
	 * @param candlestick Candlestick
	 * @return Bar1M bar1M
	 */
	public static Bar1M fromCandlestick(Candlestick candlestick) {
		Bar1M bar1M = new Bar1M(candlestick.timestamp(), candlestick.open(), candlestick.high(), candlestick.low(), 
								candlestick.close(), candlestick.volume());
		return bar1M;
	}
	
	
	//TODO needs to be fixed to use Candlestick instead...
	@Deprecated
    public static List<Bar1M> parseYahooChartJson(String jsonStr) throws IOException {
        final ObjectMapper mapper;
        mapper = new ObjectMapper();
        JsonNode root = mapper.readTree(jsonStr);
        List<Bar1M> parsedBars = new ArrayList<>();

        JsonNode resultNode = root.path("chart").path("result");
        if (resultNode.isMissingNode() || !resultNode.isArray() || resultNode.isEmpty()) {
            JsonNode errorNode = root.path("chart").path("error");
            throw new IOException("Yahoo Finance payload error: " + errorNode.path("description").asText());
        }

        JsonNode firstResult = resultNode.get(0);
        JsonNode timestamps = firstResult.path("timestamp");
        JsonNode quote = firstResult.path("indicators").path("quote").get(0);

        if (timestamps.isMissingNode() || !timestamps.isArray()) {
            return parsedBars; // Return empty set gracefully if the market is closed
        }

        JsonNode opens = quote.path("open");
        JsonNode highs = quote.path("high");
        JsonNode lows = quote.path("low");
        JsonNode closes = quote.path("close");
        JsonNode volumes = quote.path("volume");

        for (int i = 0; i < timestamps.size(); i++) {
        	
            // Filter out null elements caused by data gaps or missing trade ticks
			if (opens.get(i).isNull() || highs.get(i).isNull() || lows.get(i).isNull() || closes.get(i).isNull()
					|| volumes.get(i).isNull() || volumes.get(i).asLong() < 1)
				continue;
            
            long t = timestamps.get(i).asLong(); // <-- EXTRA REAL UNIX MOMENT HERE
            String ts = TimeUtil.getTimestamp(t);
            double o = opens.get(i).asDouble();
            double h = highs.get(i).asDouble();
            double l = lows.get(i).asDouble();
            double c = closes.get(i).asDouble();
            long v = volumes.get(i).asLong();
            //parsedBars.add(new Bar1M(t, o, h, l, c, v));
            parsedBars.add(new Bar1M(ts, o, h, l, c, v));
        }

        return parsedBars;
    }
	
	
}
