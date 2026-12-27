package net.daveray.ddqn.util;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

@JsonIgnoreProperties(ignoreUnknown = true)
public record Quote(
    List<Double> open,
    List<Double> high,
    List<Double> low,
    List<Double> close,
    List<Long> volume
) {}