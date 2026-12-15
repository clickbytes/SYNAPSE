// Drop-in R8 address control. For packed_store R=4 use lane[2] as
// physical bank and lane[1:0] as row. The logical bank is always zero.
module row_control #(parameter ROWS=8)(
    input wire clk, reset, eight, in_valid, out_ready,
    output wire in_ready, out_valid, wr_bank, rd_bank,
    output wire [2:0] wr_lane, rd_lane,
    output wire wr_part, rd_half
);
    reg [3:0] w, r;
    reg [7:0] valid;
    assign wr_bank = 0;
    assign rd_bank = 0;
    assign {wr_lane,wr_part} = w;
    assign {rd_half,rd_lane} = r;
    wire pop = out_valid && out_ready;
`ifdef TURNOVER
    assign in_ready = !reset && (!valid[wr_lane] ||
        (pop && rd_half && !wr_part && wr_lane==rd_lane));
`else
    assign in_ready = !reset && !valid[wr_lane];
`endif
    assign out_valid = !reset && valid[rd_lane];
    wire push = in_ready && in_valid;
    integer i;
    always @(posedge clk) begin
        if(reset) begin
            w <= 0;
            r <= 0;
            valid <= 0;
        end else begin
            if(push) w <= w + 1;
            if(pop) r <= r + 1;
            for(i=0;i<8;i=i+1)
                if(push && wr_part && wr_lane==i) valid[i] <= 1;
                else if(pop && rd_half && rd_lane==i) valid[i] <= 0;
        end
    end
endmodule
