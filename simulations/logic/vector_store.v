// Stream little-endian chunks into alternating 512-byte activation registers.
// Payload is unspecified unless out_valid. Reset only clears ownership.
module vector_store #(parameter R=4, B=64)(
    input wire clk, reset, in_valid, out_ready,
    input wire [8*B-1:0] chunk,
    output wire in_ready, out_valid,
    output wire [4095:0] vector_out
);
    localparam N=512/B;
    reg [4095:0] a,b;
    reg wr,rd;
    reg [$clog2(N)-1:0] part;
    reg [$clog2(R)-1:0] uses;
    reg [1:0] full;
    assign in_ready=!reset && !full[wr];
    assign out_valid=!reset && full[rd];
    assign vector_out=rd ? b : a;
    genvar i;
    generate for(i=0;i<N;i=i+1) begin: entry
        always @(posedge clk) begin
            if(in_valid && in_ready && part==i) begin
                if(wr) b[8*B*i +: 8*B] <= chunk;
                else a[8*B*i +: 8*B] <= chunk;
            end
        end
    end endgenerate
    always @(posedge clk) begin
        if(reset) begin
            full<=0;
            part<=0;
            uses<=0;
            wr<=0;
            rd<=0;
        end else begin
            if(in_valid && in_ready) begin
                part<=part+1'b1;
                if(part==N-1) begin
                    full[wr]<=1;
                    wr<=!wr;
                end
            end
            if(out_valid && out_ready) begin
                uses<=uses+1'b1;
                if(uses==R-1) begin
                    full[rd]<=0;
                    rd<=!rd;
                end
            end
        end
    end
endmodule
