package net.daveray.ddqn.data;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Instant;
import java.util.List;
import java.util.logging.Logger;

import net.daveray.ddqn.env.RiskManagedMultiTimeframeMarketEnv.Bar1M;
import net.daveray.ddqn.util.CandleHelper;
import net.daveray.ddqn.util.Candlestick;


/**
 * To implement a native Java connection layer for Yahoo Finance (yfinance)
 * without relying on an external Python script, we can query Yahoo's primary
 * JSON charts endpoint directly:
 * https://query1.finance.yahoo.com/v8/finance/chart/{ticker}
 * 
 * Step 1: Create the Native Yahoo Client Core (YFinanceClient.java)
 * This client connects directly to Yahoo Finance. It parses Yahoo's complex
 * nested array response (which groups timestamps into one array and OHLC
 * metrics into another) into standard, flat objects.
 **/


public class YFinanceClient {
    private static final Logger logger = Logger.getLogger(YFinanceClient.class.getName());
    private final HttpClient httpClient;

    public YFinanceClient() {
        this.httpClient = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .build();
    }

    /**
     * Overloaded to fetch range=7d...
     */    
    public List<Bar1M> get1MinBars(String ticker, int timestamp) throws IOException, InterruptedException {
    	return (List<Bar1M>) get1MinBars(ticker, 0, true).stream()
    	        .map(CandleHelper::fromCandlestick)
    	        .toList();
    }
    
    /**
     * Overloaded to fetch by period1 = startUnix & period2 = endUnix...
     */
    public List<Candlestick> get1MinBars(String ticker, long lookbackMinutes) throws IOException, InterruptedException {
    	return (List<Candlestick>) get1MinBars( ticker, lookbackMinutes, false);
    }  
        
    /**
     * Pulls historical 1-minute intervals directly via Yahoo's public chart engine.
     * Valid range combinations for 1m granularity include max 7 days history.
     * 
     * //2026-11-09T06:42:37Z to 2026-11-13T00:55:52Z
     * //1794206557 to 1794531352
     * //1794531060 to 1794531360
     * //"https://query1.finance.yahoo.com/v8/finance/chart/%s?period1=1794531060&period2=1794531360&interval=1m",
     * 
     */
    public List<Candlestick> get1MinBars(String ticker, long lookbackMinutes, boolean range) throws IOException, InterruptedException {
    	String url=null;
    	
    	if( range ) {
            // Construct standard v8 chart endpoint with explicit UNIX ranges
             url = String.format(
            		"https://query1.finance.yahoo.com/v8/finance/chart/%s?range=8d&interval=1m",
            		ticker
            );       		
    	}

    	else if( lookbackMinutes > 0 )  {
            // Subtract 60s from period1 so Yahoo's 0-volume anchor candle is the previous bar,
            // and add 60s to period2 so our target candle is closed and populated.
    		long endUnix = Instant.now().getEpochSecond() + 60L;            
            long startUnix = lookbackMinutes - 60L;
            // Construct standard v8 chart endpoint with explicit UNIX ranges
             url = String.format(
                     "https://query1.finance.yahoo.com/v8/finance/chart/%s?period1=%d&period2=%d&interval=1m",
            		ticker, startUnix, endUnix
            );    		
    	}
    	
    	logger.info("[YFINANCE] Requesting REST Endpoint URI: " + url);

        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(url))
                .header("Accept", "application/json")
                .header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36") // Mimic a browser to bypass strict rate limit blocks
                .GET()
                .build();

        HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
        if(range) {
        	logger.fine(String.format("httpResponse=%s", response) ); //suppress 8d candle output
        } else {
        	logger.fine(String.format("httpResponse=%s , response.body()=%s", response, response.body()) );
        }
        
        if (response.statusCode() >= 400) {
            throw new RuntimeException("Yahoo API HTTP Error Status " + response.statusCode() + ": " + response.body());
        }
        
    	return  CandleHelper.parseValidCandles(response.body());
    }
    

}
