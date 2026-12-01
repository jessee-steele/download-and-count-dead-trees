# ggplot2 version of or_stable_nirv_by_level.py: dead trees per hectare by NAIP year on Oregon
# hectares whose Landsat NIRv (date-matched, or peak-summer if the CSV says so) stayed within +-0.02 from 2012 to 2022, split by NIRv
# level (terciles of each hectare's mean NIRv over the five years) and by dead-tree change
# 2012 -> 2022 (All, increased > +5, stable +-5, decreased < -5).
#
# Input: or_stable_nirv_by_level.csv (same folder by default), one row per level x group x year:
#   nirv_level, nirv_lo, nirv_hi, group, year, hectares, mean, std, median, p10, p25, p75, p90,
#   share_ge1, share_ge50, total, nirv_mean
# Output beside the CSV:
#   or_stable_nirv_by_level_ggplot.png / .pdf      one panel per NIRv level, mean line per group
#   or_stable_nirv_by_level_sd_ggplot.png / .pdf   grid (rows level, columns group): mean +-1 / +-0.5 SD
#   or_stable_nirv_by_level_pct_ggplot.png / .pdf  same grid: median, 25-75th and 10-90th percentiles
# Needs: ggplot2.
#
# Usage:  Rscript or_stable_nirv_by_level.R [path/to/or_stable_nirv_by_level.csv]
# Also works on the 1 km CSV of or_1km_stable_nirv.py (or_1km_stable_nirv_by_level.csv): the
# unit switches to km2 cells when the file name contains "1km", and outputs are named after the CSV.

library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
csv  <- if (length(args) >= 1) args[1] else "or_stable_nirv_by_level.csv"
d    <- read.csv(csv, fileEncoding = "UTF-8", check.names = FALSE)
out_dir <- dirname(normalizePath(csv))

# ---- settings to tweak ---------------------------------------------------------------
free_y <- FALSE                              # TRUE: each grid row gets its own y range
levels_order <- c("High NIRv", "Medium NIRv", "Low NIRv")
groups <- unique(d$group)
short  <- setNames(sub(" \\(.*$", "", groups), groups); short[grepl("^All", groups)] <- "All"
pal    <- setNames(c("#1f1f1d", "#e07b28", "#2a78d6", "#1a9e77"), groups)
is_1km <- grepl("1km", basename(csv))
unit   <- if (is_1km) "km\u00b2 cell" else "hectare"   # "dead trees per <unit>"
cell   <- if (is_1km) "km\u00b2" else "ha"              # count label
tm_lab <- sub("^.*(\u00b1[0-9.]+).*$", "\\1", grep("stable \\(", unique(d$group), value = TRUE)[1])  # dead-tree margin
prefix <- sub("\\.csv$", "", basename(csv))           # output file names follow the CSV
title  <- sprintf("OR: dead trees on %ss with stable NIRv 2012\u20132022 by NIRv level", unit)
nirv_desc <- if ("nirv_band" %in% names(d) && d$nirv_band[1] == "summer") "Peak-summer (Jul\u2013Aug median)" else "Date-matched"
mask_note <- if ("forest_min" %in% names(d) && d$forest_min[1] > 0) sprintf("; hectares with NLCD 1985 forest \u2265 %g", d$forest_min[1]) else ""
# ---------------------------------------------------------------------------------------

lv_lab <- sapply(levels_order, function(l) {
  r <- d[d$nirv_level == l, ][1, ]
  sprintf("%s\nmean NIRv %.3f–%.3f", l, r$nirv_lo, r$nirv_hi)
})
d$level <- factor(d$nirv_level, levels = levels_order, labels = lv_lab)
d$group <- factor(d$group, levels = groups)
d$grp_short <- factor(short[as.character(d$group)], levels = short)
years <- sort(unique(d$year))

theme_dv <- theme_minimal(base_size = 11) +
  theme(plot.background   = element_rect(fill = "#fcfcfb", colour = NA),
        panel.grid.minor  = element_blank(),
        panel.grid.major  = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line         = element_line(colour = "#6b6b66", linewidth = 0.3),
        axis.text         = element_text(colour = "#6b6b66"),
        strip.text        = element_text(hjust = 0, face = "bold", colour = "#1f1f1d"),
        strip.text.y      = element_text(angle = 0, hjust = 0),
        panel.spacing     = unit(1.1, "lines"),
        plot.title        = element_text(colour = "#1f1f1d", size = 13),
        plot.subtitle     = element_text(colour = "#6b6b66", size = 9),
        plot.title.position = "plot")
x_scale <- scale_x_continuous(breaks = years, labels = ifelse(years == 2014, "", years))
save2 <- function(p, name, w, h) {
  f <- file.path(out_dir, name)
  ggsave(f, p, width = w, height = h, dpi = 200, bg = "#fcfcfb")
  ggsave(sub("\\.png$", ".pdf", f), p, width = w, height = h, bg = "#fcfcfb", device = cairo_pdf)
  message("wrote ", f)
}
ha_lab <- function(x) {   # "n ha" label per panel, from the first year's row
  r <- x[x$year == min(years), ]
  r$lab <- paste0(format(r$hectares, big.mark = ",", trim = TRUE), paste0(" ", cell))
  r
}

# ---- 1: means, one panel per NIRv level -----------------------------------------------
ends <- d[d$year == max(years), ]
ends$lab <- sprintf("%s\n%s %s", ends$grp_short, format(ends$hectares, big.mark = ",", trim = TRUE), cell)
gap <- max(d$mean) * 0.085                      # spread end labels within each panel so they do not overlap
ends <- do.call(rbind, lapply(split(ends, ends$level), function(e) {
  e <- e[order(e$mean), ]; e$ylab <- e$mean
  for (k in seq_len(nrow(e))[-1]) e$ylab[k] <- max(e$ylab[k], e$ylab[k - 1] + gap)
  e
}))
p1 <- ggplot(d, aes(year, mean, colour = group, group = group)) +
  geom_line(aes(linewidth = grepl("^All", group))) +
  geom_point(size = 2.6, stroke = 1.2, shape = 21, fill = NA, colour = "#fcfcfb") +
  geom_point(size = 2.1) +
  geom_text(data = ends, aes(y = ylab, label = lab), hjust = 0, nudge_x = 0.4, size = 2.8, lineheight = 0.9,
            colour = "#1f1f1d") +
  facet_wrap(~ level, nrow = 1) +
  coord_cartesian(clip = "off") +
  scale_colour_manual(values = pal, guide = "none") +
  scale_linewidth_manual(values = c(`TRUE` = 1.5, `FALSE` = 1.0), guide = "none") +
  scale_x_continuous(breaks = years, labels = ifelse(years == 2014, "", years),
                     expand = expansion(mult = c(0.03, 0.45))) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.06))) +
  labs(title = title,
       subtitle = paste0(nirv_desc, " NIRv change within ±0.02; NIRv level = terciles of mean NIRv over the five years; lines split by dead-tree change 2012→2022", mask_note),
       x = "NAIP year", y = paste("Mean dead trees per", unit)) +
  theme_dv
save2(p1, paste0(prefix, "_ggplot.png"), 14, 5)

# ---- 2 and 3: grids, rows = NIRv level, columns = dead-tree group ---------------------
grid_plot <- function(kind) {
  if (kind == "sd") {
    d$line <- d$mean
    d$lo_out <- pmax(d$mean - d$std, 0);     d$hi_out <- d$mean + d$std
    d$lo_in  <- pmax(d$mean - d$std / 2, 0); d$hi_in  <- d$mean + d$std / 2
    fmt <- "%.1f"; what <- sprintf("mean \u00b1 1 SD (light) and \u00b1 0.5 SD (dark); SD across %ss, bands cut at 0", unit)
  } else {
    d$line <- d$median
    d$lo_out <- d$p10; d$hi_out <- d$p90; d$lo_in <- d$p25; d$hi_in <- d$p75
    fmt <- "%.0f"; what <- sprintf("median with 25th\u201375th (dark) and 10th\u201390th (light) percentiles across %ss", unit)
  }
  ggplot(d, aes(year, line, colour = group, fill = group)) +
    geom_ribbon(aes(ymin = lo_out, ymax = hi_out), alpha = 0.15, colour = NA) +
    geom_ribbon(aes(ymin = lo_in, ymax = hi_in), alpha = 0.30, colour = NA) +
    geom_line(linewidth = 1.0) +
    geom_point(size = 2.4, stroke = 1.1, shape = 21, fill = NA, colour = "#fcfcfb") +
    geom_point(size = 2.0) +
    geom_text(aes(label = sprintf(fmt, line)), vjust = -1.1, size = 2.6, colour = "#1f1f1d") +
    geom_text(data = ha_lab(d), aes(x = -Inf, y = Inf, label = lab), hjust = -0.15, vjust = 1.3,
              size = 2.7, colour = "#6b6b66", inherit.aes = FALSE) +
    facet_grid(level ~ grp_short, scales = if (free_y) "free_y" else "fixed") +
    scale_colour_manual(values = pal, guide = "none") +
    scale_fill_manual(values = pal, guide = "none") +
    x_scale +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
    labs(title = title, subtitle = paste0("Rows: ", tolower(nirv_desc), " NIRv level; columns: dead-tree change 2012→2022 (", tm_lab, if (is_1km) " per km\u00b2" else "", "); ", what, mask_note),
         x = "NAIP year", y = paste("Dead trees per", unit)) +
    theme_dv
}
save2(grid_plot("sd"),  paste0(prefix, "_sd_ggplot.png"),  14, 10)
save2(grid_plot("pct"), paste0(prefix, "_pct_ggplot.png"), 14, 10)

# ---- 4: pooled over NIRv levels (one panel); group lines semi-transparent, "All" solid ----------
# Exact pooled mean = hectare-weighted mean of the per-level means (levels are disjoint).
alpha_groups <- 0.45                             # transparency of the increased / stable / decreased lines
pool <- do.call(rbind, lapply(split(d, list(d$group, d$year), drop = TRUE), function(x)
  data.frame(group = x$group[1], grp_short = x$grp_short[1], year = x$year[1],
             hectares = sum(x$hectares), mean = sum(x$mean * x$hectares) / sum(x$hectares))))
pool$is_all <- grepl("^All", pool$group)
pool$alpha  <- ifelse(pool$is_all, 1, alpha_groups)
pend <- pool[pool$year == max(years), ]
pend$lab <- sprintf("%s\n%s %s", pend$grp_short, format(pend$hectares, big.mark = ",", trim = TRUE), cell)
pend <- pend[order(pend$mean), ]; pend$ylab <- pend$mean
pgap <- max(pool$mean) * 0.07
for (k in seq_len(nrow(pend))[-1]) pend$ylab[k] <- max(pend$ylab[k], pend$ylab[k - 1] + pgap)
p4 <- ggplot(pool, aes(year, mean, colour = group, group = group)) +
  geom_line(aes(linewidth = is_all, alpha = alpha)) +
  geom_point(size = 2.9, stroke = 1.3, shape = 21, fill = NA, colour = "#fcfcfb") +
  geom_point(aes(alpha = alpha), size = 2.3) +
  geom_text(data = pend, aes(y = ylab, label = lab), hjust = 0, nudge_x = 0.4, size = 3, lineheight = 0.9,
            colour = "#1f1f1d") +
  coord_cartesian(clip = "off") +
  scale_colour_manual(values = pal, guide = "none") +
  scale_alpha_identity() +
  scale_linewidth_manual(values = c(`TRUE` = 1.6, `FALSE` = 1.1), guide = "none") +
  scale_x_continuous(breaks = years, labels = ifelse(years == 2014, "", years),
                     expand = expansion(mult = c(0.03, 0.3))) +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.06))) +
  labs(title = sprintf("OR: dead trees on %ss with stable NIRv 2012–2022", unit),
       subtitle = paste0(nirv_desc, " NIRv change within ±0.02; lines split by dead-tree change 2012→2022 (",
                         tm_lab, ")", if (nzchar(mask_note)) paste0(";\n", sub("^; ", "", mask_note)) else ""),
       x = "NAIP year", y = paste("Mean dead trees per", unit)) +
  theme_dv
save2(p4, paste0(prefix, "_pooled_ggplot.png"), 8, 5.5)
