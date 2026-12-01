# =====================================================================================================
# Figure: share of forest hectares flagged by a Landsat loss product
# (Hansen GFC or LCMS loss on >= 5% of the hectare, loss Y-10..Y), by peak-summer NIRv decile, all western
# states pooled. The "All states" panel of west_deciles_nirv_west.png plus a 0-24 dead trees/ha line
# (west_deciles_low.csv from analysis/loss_compare_low_bin.py, binned with the same NIRv cut-points).
#
# Run in RStudio (source or line by line) or:  Rscript fig_west_deciles_nirv_all_states.R
# Needs: ggplot2. On Rivanna:  module load gcc/11.4.0 openmpi/4.1.4 R/4.5.0
#
# Data: west_deciles.csv from analysis/loss_compare_west.py, one row per
#   state x index x scheme x window x product x dead-tree bin x decile:
#   state          "AZ" ... "WY", "All states"
#   index          "NIRv" / "SAVI"
#   scheme         "west" = fixed decile cut-points of all states pooled; "state" = deciles within each state
#   window         "w10" (Y-10..Y), "w5" (Y-5..Y), "all" (any year up to Y); Y = the state's NAIP year
#   product        "either" (Hansen or LCMS), "hansen", "lcms", "stress" (LCMS insect/disease/drought)
#   trees          "25–49", "50–99", "≥100" dead trees/ha
#   decile, index_median (median index value in the decile), hectares, share_flagged (0-1)
#
# Everything you are likely to change is in SECTION 1.
# =====================================================================================================

library(ggplot2)

# =====================================================================================================
# SECTION 1 - SETTINGS
# =====================================================================================================

# ---- files ------------------------------------------------------------------------------------------
season   <- "may_aug"                 # "may_aug": only hectares flown May 1-Aug 31 (season_may_aug/); "all": every hectare
scheme   <- "state"                   # "state": deciles within each state, pooled (west_deciles_nirv_state.png)
                                      # "west": fixed deciles of all states pooled (west_deciles_nirv_west.png)
data_dir <- file.path("/scratch/rxv7nr/naip_pc/_analysis/loss_compare/west", if (season == "may_aug") "season_may_aug" else "")
csv_file <- file.path(data_dir, "west_deciles.csv")
low_file <- file.path(data_dir, "west_deciles_low.csv")   # 0-24 line; set to NULL to leave it out
out_file <- file.path(data_dir, paste0("fig_west_deciles_nirv_all_states_0_24", if (scheme == "state") "_state" else "", ".png"))   # .png, .pdf, .svg or .tiff
fig_w    <- 6                         # inches
fig_h    <- 4.9
dpi      <- 300

# ---- what to plot -----------------------------------------------------------------------------------
sel_state   <- "All states"           # or one state, e.g. "OR"
sel_index   <- "NIRv"                 # "NIRv" or "SAVI"
sel_scheme  <- scheme                # set at the top
sel_window  <- "w10"                  # "w10", "w5" or "all"
sel_product <- "either"               # "either", "hansen", "lcms" or "stress"

# ---- lines: one entry per dead-tree bin -------------------------------------------------------------
line_names <- c("0–24" = "0–24 dead trees/ha", "25–49" = "25–49 dead trees/ha", "50–99" = "50–99 dead trees/ha", "≥100" = "≥100 dead trees/ha")
line_cols  <- c("0–24" = "#a8a7a1", "25–49" = "#9ec5f0", "50–99" = "#2a78d6", "≥100" = "#0b3d7a")
line_width <- 1.0
point_size <- 2.0
ring_size  <- 2.6                     # white ring around the dot (set equal to point_size to remove)
ring_col   <- "#fcfcfb"

# ---- labels: "end" = text at the end of each line, "legend" = legend box, "none" ---------------------
label_mode      <- "legend"
end_label_size  <- 2.8
end_label_nudge <- 0.004              # NIRv units to the right of the last point
end_label_gap   <- 4                  # minimum vertical spacing between end labels (percentage points)
x_right_space   <- 0.30               # extra room on the right for end labels (share of the x range)
legend_pos      <- c(0.03, 0.05)      # inside the panel (x, y in 0-1) when label_mode = "legend"

# ---- axes -------------------------------------------------------------------------------------------
y_limits <- c(0, 100)                 # e.g. c(50, 100) to zoom in
y_breaks <- seq(0, 100, 20)
x_breaks <- seq(0.05, 0.20, 0.05)     # waiver() = automatic
x_title  <- "Peak-summer NIRv (decile medians)"
y_title  <- "Flagged by Hansen or LCMS (%)"

# ---- titles -----------------------------------------------------------------------------------------
title    <- "Hectares flagged by a loss product, by NIRv and dead trees"
subtitle <- paste0("All western states, forest hectares; NIRv deciles cut on the hectares with ≥ 25 dead trees\n",
                   if (scheme == "state") "(deciles within each state, then pooled)\n" else "(fixed deciles of all states pooled)\n",
                   "Flagged = Hansen GFC or LCMS loss on ≥ 5% of the hectare, Y−10 to the NAIP year",
                   if (season == "may_aug") "\nOnly hectares with NAIP flown May 1–Aug 31" else "")
# title <- NULL; subtitle <- NULL    # uncomment to drop them

# ---- look -------------------------------------------------------------------------------------------
base_size <- 10
font      <- ""                       # e.g. "Helvetica", "Arial"; "" = default
col_ink   <- "#1f1f1d"
col_muted <- "#6b6b66"
col_grid  <- "#e4e3df"
col_bg    <- "#fcfcfb"                # "white" for print

# =====================================================================================================
# SECTION 2 - DATA
# =====================================================================================================
d <- read.csv(csv_file, fileEncoding = "UTF-8", check.names = FALSE)
if (!is.null(low_file)) d <- rbind(d, read.csv(low_file, fileEncoding = "UTF-8", check.names = FALSE)[, names(d)])
d <- d[d$state == sel_state & d$index == sel_index & d$scheme == sel_scheme &
       d$window == sel_window & d$product == sel_product, ]
if (nrow(d) == 0) stop("no rows match the selection in SECTION 1")
d$pct  <- 100 * d$share_flagged
d$bin  <- factor(d$trees, levels = names(line_names))
d <- d[order(d$bin, d$decile), ]

# =====================================================================================================
# SECTION 3 - LABELS
# =====================================================================================================
ends <- do.call(rbind, lapply(split(d, d$bin, drop = TRUE), function(g) g[which.max(g$decile), ]))
ends$lab <- line_names[as.character(ends$bin)]
ends <- ends[order(ends$pct), ]; ends$ylab <- ends$pct            # spread labels upwards
for (k in seq_len(nrow(ends))[-1]) ends$ylab[k] <- max(ends$ylab[k], ends$ylab[k - 1] + end_label_gap)

# =====================================================================================================
# SECTION 4 - PLOT
# =====================================================================================================
p <- ggplot(d, aes(index_median, pct, colour = bin, group = bin)) +
  geom_line(linewidth = line_width) +
  geom_point(size = ring_size, stroke = 1.2, shape = 21, fill = NA, colour = ring_col) +
  geom_point(size = point_size) +
  coord_cartesian(ylim = y_limits, clip = "off") +
  scale_colour_manual(values = line_cols, labels = line_names, name = NULL,
                      guide = if (label_mode == "legend") "legend" else "none") +
  scale_x_continuous(breaks = x_breaks,
                     expand = expansion(mult = c(0.03, if (label_mode == "end") x_right_space else 0.03))) +
  scale_y_continuous(breaks = y_breaks, expand = expansion(mult = c(0, 0.02))) +
  labs(title = title, subtitle = subtitle, x = x_title, y = y_title) +
  theme_minimal(base_size = base_size, base_family = font) +
  theme(plot.background  = element_rect(fill = col_bg, colour = NA),
        panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = col_grid, linewidth = 0.3),
        axis.line        = element_line(colour = col_muted, linewidth = 0.3),
        axis.text        = element_text(colour = col_muted),
        axis.title       = element_text(colour = col_ink),
        legend.position  = if (label_mode == "legend") "inside" else "none",
        legend.position.inside = legend_pos,
        legend.justification   = c(0, 0),
        legend.text      = element_text(colour = col_ink, size = base_size - 2),
        plot.title       = element_text(colour = col_ink, size = base_size + 2),
        plot.subtitle    = element_text(colour = col_muted, size = base_size - 1.5),
        plot.title.position = "plot")
if (label_mode == "end")
  p <- p + geom_text(data = ends, aes(y = ylab, label = lab), hjust = 0, nudge_x = end_label_nudge,
                     size = end_label_size, colour = col_ink, family = font)

if (interactive()) print(p)
ggsave(out_file, p, width = fig_w, height = fig_h, dpi = dpi, bg = col_bg)
message("wrote ", out_file)
