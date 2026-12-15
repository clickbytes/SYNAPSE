// One packed bank per group. Reset flushes both banks and samples mode.
module row_control #(parameter ROWS=0)(
    input wire clk, reset, eight, in_valid, out_ready,
    output wire in_ready, out_valid,
    output reg wr_bank, rd_bank,
    output wire [2:0] wr_lane, rd_lane,
    output wire wr_part, rd_half
);
    reg mode;
    reg [3:0] w, r;
    reg [1:0] full;
    wire wide = ROWS == 0 ? mode : ROWS == 8;
    wire [3:0] last = {wide,3'b111};
    assign in_ready = !reset && !full[wr_bank];
    assign out_valid = !reset && full[rd_bank];
    assign wr_lane = w[3:1];
    assign wr_part = w[0];
    assign rd_lane = {wide && r[2],r[1:0]};
    assign rd_half = wide ? r[3] : r[2];
    wire push = in_ready && in_valid;
    wire pop = out_valid && out_ready;
    always @(posedge clk) begin
        if (reset) begin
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
