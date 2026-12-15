// One packed bank per group. Reset flushes both banks and samples mode.
module row_control #(parameter ROWS=0)(
    input wire clk, reset, eight, in_valid, out_ready,
    output wire in_ready, out_valid,
    output reg wr_bank, rd_bank,
    output wire [2:0] wr_lane, rd_lane,
`ifdef DRAIN
`ifdef ISSUE
    input wire request,
`ifdef HOLD
    input wire advance,
`endif
    input wire [6:0] last_column,
    output wire idle, issue, complete, slot_ready,
    output reg [6:0] column,
    output reg [3:0] row,
`else
    input wire request, idle,
`endif
    output wire ack,
`endif
    output wire wr_part, rd_half
);
    reg mode;
    reg [3:0] w, r;
    reg [1:0] full;
    wire wide = ROWS == 0 ? mode : ROWS == 8;
    wire [3:0] last = {wide,3'b111};
`ifdef DRAIN
    // Request is held from the tile boundary until the switch edge.
    assign ack = !reset && request && idle && (full == 0) && (w == 0);
    wire initialize = reset || ack;
    assign in_ready = !reset && !request && !full[wr_bank];
`else
    wire initialize = reset;
    assign in_ready = !reset && !full[wr_bank];
`endif
    assign out_valid = !reset && full[rd_bank];
    assign wr_lane = w[3:1];
    assign wr_part = w[0];
    assign rd_lane = {wide && r[2],r[1:0]};
    assign rd_half = wide ? r[3] : r[2];
    wire push = in_ready && in_valid;
`ifdef ISSUE
    // out_ready means arithmetic can accept the forwarded beat this cycle.
    reg occupied;
    reg [11:0] flight;
`ifndef HOLD
    wire advance = 1'b1;
`endif
    assign issue = occupied && out_ready && !reset && advance;
    assign slot_ready = !occupied || issue;
    wire pop = out_valid && slot_ready;
    assign complete = flight[11] && !reset && advance;
    // The final stage retires before the acknowledgement edge.
    assign idle = !occupied && !(|flight[10:0]) && (advance || !flight[11]);
    wire [3:0] mask = wide ? 4'd7 : 4'd3;
    always @(posedge clk) begin
        if (initialize) begin
            occupied <= 0;
            flight <= 0;
            column <= 0;
            row <= 0;
        end else begin
            if (advance) flight <= {flight[10:0], issue};
            if (slot_ready)
                occupied <= out_valid;
            row <= !issue ? row :
                   ((row & mask) == mask && column != last_column) ?
                   (row & ~mask) : row + 1'b1;
            column <= issue && ((row & mask) == mask) ?
                      (column == last_column ? 0 : column + 1'b1) : column;
        end
    end
`else
    wire pop = out_valid && out_ready;
`endif
    always @(posedge clk) begin
        if (initialize) begin
            mode <= eight;
            full <= 0;
            wr_bank <= 0;
            rd_bank <= 0;
            w <= 0;
            r <= 0;
        end else begin
            if (push) begin
                w <= w == last ? 0 : w + 1'b1;
                if (w == last) begin
                    full[wr_bank] <= 1;
                    wr_bank <= !wr_bank;
                end
            end
            if (pop) begin
                r <= r == last ? 0 : r + 1'b1;
                if (r == last) begin
                    full[rd_bank] <= 0;
                    rd_bank <= !rd_bank;
                end
            end
        end
    end
endmodule
