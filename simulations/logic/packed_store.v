// Fixed two-bank register implementation. Ignore unused high bits of beat two.
module packed_store #(parameter R=4)(
    input wire clk, write, wr_bank, rd_bank, wr_part,
    input wire [$clog2(R)-1:0] wr_lane, rd_lane,
    input wire [1023:0] chunk,
    output wire [1679:0] block
);
    reg [1679:0] data [0:2*R-1];
    genvar i;
    generate for (i=0;i<2*R;i=i+1) begin: entry
        always @(posedge clk) begin
            if (write && {wr_bank,wr_lane} == i) begin
                if (wr_part) data[i][1679:1024] <= chunk[655:0];
                else data[i][1023:0] <= chunk;
            end
        end
    end endgenerate
    assign block = data[{rd_bank,rd_lane}];
endmodule
